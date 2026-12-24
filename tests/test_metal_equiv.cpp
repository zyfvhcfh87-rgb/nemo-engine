// Metal backend == CPU reference backend, on SYNTHETIC data only (tests/orch_synth.hpp).
// Never opens real weights, manifest, params.json or tekken.json. Largest buffer: one
// metal-shaped mini model's dense.bin (17.4 MB, mmapped; 7 variants under build/metal/).
// NEMO_DIAG=1: also prints an op-by-op CPU-vs-Metal drift trace (each backend free-running).
//
// usage: test_metal_equiv <scratch dir> [test name substring]   (tests/run_metal.sh passes build/metal)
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
#include <map>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <string>
#include <tuple>
#include <vector>

#include "core/backend.hpp"
#include "core/cpu_ops.hpp"
#include "core/image_io.hpp"
#include "core/kvcache.hpp"
#include "core/model.hpp"
#include "core/mtp.hpp"
#include "core/sampler.hpp"
#include "core/weights.hpp"
#include "auto_ckpt_check.hpp"
#include "auto_resume_check.hpp"
#include "mtp_append_check.hpp"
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

// Page-aligned anonymous mapping (like the caches), so the Metal backend binds it in place
// (register_region). A registered region must stay valid for the backend's lifetime
// (Backend::register_region; PageArena never unmaps a chunk for the same reason), but Pages
// are scoped per test case while the backends live on. So the destructor frees the pages and
// keeps the ADDRESS RANGE reserved (PROT_NONE) for the rest of the process: a later allocation
// can never land inside a range some backend still has registered. With a plain munmap it can
// (ASan's mmap-backed large allocations reuse freed ranges): Metal then resolves that input
// pointer to the stale region's no-copy MTLBuffer and the GPU reads the OLD pages instead of
// staging the input (REPORT-densewide.md addendum).
struct Pages {
    uint8_t* p = nullptr;
    size_t n = 0;
    explicit Pages(size_t bytes) : n((bytes + 16383) / 16384 * 16384) {
        void* m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (m == MAP_FAILED) throw std::bad_alloc();
        p = static_cast<uint8_t*>(m);
    }
    ~Pages() {   // memory back to the OS, range kept (falls back to munmap if the remap fails)
        if (mmap(p, n, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0) == MAP_FAILED) munmap(p, n);
    }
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
        // Token batching invariance (multi-token verify / prefill rely on it): an n-token
        // matmul is bitwise n one-token calls, on every weight type.
        bool tile_ok = true;
        double tile_err = 0.0;
        for (const int nn : {1, 7, 8, 9, 13, 20}) {
            const std::vector<float> Xn = G.vec(size_t(nn) * C);
            for (const ref::DenseW* W : {&Wb, &Wf, &W8}) {
                std::vector<float> Yb(size_t(nn) * R), Y1(static_cast<size_t>(R)), Yc(size_t(nn) * R);
                mtl->matmul(*W, Xn.data(), nn, Yb.data());
                cpu->matmul(*W, Xn.data(), nn, Yc.data());
                for (int t = 0; t < nn; ++t) {
                    mtl->matmul(*W, Xn.data() + size_t(t) * C, 1, Y1.data());
                    tile_ok &= std::memcmp(Y1.data(), Yb.data() + size_t(t) * R, size_t(R) * 4) == 0;
                }
                tile_err = std::max(tile_err, cmp(Yb, Yc).max_rel);
            }
        }
        CHECK(tile_ok && tile_err < kTolOp);
        std::printf("    matmul n in {1,7,8,9,13,20}: == per-token metal calls bitwise %s; vs cpu rel err %.1e\n",
                    tile_ok ? "yes" : "NO", tile_err);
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
    // Cases 2-3: the real layer dims (H24 DV64 NH3). Every case also runs on a backend with
    // gdp_fused_prep off (conv q/k/v + gates as four dispatches): y and state must be BITWISE
    // the fused gdp_prep dispatch's (dense-wide round).
    // The per-case state Pages are registered with mtl / mtu and die at the end of each case:
    // their ranges must stay reserved (see Pages), else a later case's large inputs can land in
    // a dead registered range and be read from its stale pages (ASan: chunk 0's k / v in case 3).
    {
        uint8_t* dead = nullptr;
        size_t dn = 0;
        {
            Pages t(size_t(1) << 20);
            dead = t.p;
            dn = t.n;
        }
        CHECK(msync(dead, dn, MS_ASYNC) == 0);   // still mapped (PROT_NONE); munmap'ed: ENOMEM
    }
    BackendOptions unf = metal_opts();
    unf.gdp_fused_prep = false;
    auto mtu = make_backend(BackendKind::Metal, unf);
    for (int lbcase = 0; lbcase < 4; ++lbcase) {
        const bool real = lbcase >= 2;
        ref::GdpDims gd;
        gd.H = real ? 24 : 2; gd.DK = 128; gd.DV = real ? 64 : 16; gd.NH = 3; gd.KCONV = 4;
        ref::GdpParams gp;
        gp.q_conv = G.vec(size_t(gd.cq()) * 4, 0.5f);
        gp.k_conv = G.vec(size_t(gd.ck()) * 4, 0.5f);
        gp.v_conv = G.vec(size_t(gd.cv()) * 4, 0.5f);
        gp.A_log.clear();
        gp.dt_bias.clear();
        for (int h = 0; h < gd.H; ++h) {
            gp.A_log.push_back(std::log(h % 2 ? 9.f : 2.f) + 0.01f * float(h));
            gp.dt_bias.push_back((h % 2 ? -3.2f : -2.5f) + 0.02f * float(h));
        }
        gp.o_norm = G.vec(size_t(gd.H * gd.DV), 0.1f);
        for (float& x : gp.o_norm) x += 1.f;
        gp.has_lower_bound = lbcase % 2 == 1;
        gp.lower_bound = -0.15f;
        GdpShape gs{gd.H, gd.DK, gd.DV, gd.NH, gd.KCONV};
        Pages rc(gs.layer_bytes()), rm(gs.layer_bytes()), ru(gs.layer_bytes());   // zero state; metal's in a registered region
        mtl->register_region(rm.p, rm.n);
        mtu->register_region(ru.p, ru.n);
        auto state = [&](uint8_t* b) {
            return ref::GdpState{reinterpret_cast<float*>(b + gs.off_S()), reinterpret_cast<float*>(b + gs.off_conv_q()),
                                 reinterpret_cast<float*>(b + gs.off_conv_k()), reinterpret_cast<float*>(b + gs.off_conv_v())};
        };
        Err ey;
        bool ybits = true;
        for (int chunk = 0; chunk < 3; ++chunk) {
            const int n = chunk == 0 ? 9 : 1;
            const std::vector<float> q = G.vec(size_t(n) * gd.cq()), k = G.vec(size_t(n) * gd.ck()), v = G.vec(size_t(n) * gd.cv()),
                                     b = G.vec(size_t(n) * gd.H * gd.NH), a = G.vec(size_t(n) * gd.H), z = G.vec(size_t(n) * gd.H * gd.DV);
            const GdpProj in{q.data(), k.data(), v.data(), b.data(), a.data(), z.data()};
            std::vector<float> yc(size_t(n) * gd.H * gd.DV), ym(yc.size()), yu(yc.size());
            cpu->gdp_mixer(gd, gp, n, in, state(rc.p), yc.data());
            mtl->gdp_mixer(gd, gp, n, in, state(rm.p), ym.data());
            mtu->gdp_mixer(gd, gp, n, in, state(ru.p), yu.data());
            ey.merge(cmp(ym, yc));
            ybits = ybits && std::memcmp(ym.data(), yu.data(), ym.size() * 4) == 0;
        }
        const Err es = cmp(reinterpret_cast<const float*>(rm.p), reinterpret_cast<const float*>(rc.p), gs.layer_bytes() / 4);
        const bool sbits = std::memcmp(rm.p, ru.p, gs.layer_bytes()) == 0;
        CHECK(ey.max_rel < kTolOp && es.max_rel < kTolOp);
        CHECK(ybits && sbits);
        std::printf("    gdp_mixer H%d DK128 DV%d NH3, chunks 9+1+1, lower_bound %s: y rel err %.1e, state (S+conv, in place) %.1e;"
                    " fused gdp_prep vs 4 dispatches: y %s, state %s\n",
                    gd.H, gd.DV, lbcase % 2 ? "-0.15" : "null ", ey.max_rel, es.max_rel, ybits ? "BITWISE" : "DIFFER",
                    sbits ? "BITWISE" : "DIFFER");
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

// =====================================================================================
// 1a. glue ops (host loops before the batching round) + the deferred execution contract
// =====================================================================================
static size_t bits_differ(const float* a, const float* b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) d += std::memcmp(a + i, b + i, 4) != 0;
    return d;
}

static void test_glue_ops() {
    auto cpu = make_cpu_backend();
    auto mtl = make_backend(BackendKind::Metal, metal_opts());
    Gauss G(11);
    // wide_read_norm / wide_write: S = 3 streams, D = 64 (mini) and 3072 (> one threadgroup row)
    for (int D : {64, 3072}) {
        const int n = 5, S = 3;
        const std::vector<float> st = G.vec(size_t(n) * S * D), lg = G.vec(size_t(S)), nw = G.vec(size_t(D), 0.2f),
                                 wl = G.vec(size_t(S)), rl = G.vec(size_t(S)), u = G.vec(size_t(n) * D, 0.1f);
        std::vector<float> oc(size_t(n) * D), om(oc.size());
        cpu->wide_read_norm(n, S, D, st.data(), lg.data(), nw.data(), 1e-5f, oc.data());
        mtl->wide_read_norm(n, S, D, st.data(), lg.data(), nw.data(), 1e-5f, om.data());
        const size_t dr = bits_differ(om.data(), oc.data(), oc.size());
        const Err er = cmp(om, oc);
        std::vector<float> sc = st, sm = st;
        cpu->wide_write(n, S, D, sc.data(), wl.data(), rl.data(), 0.25f, u.data());
        mtl->wide_write(n, S, D, sm.data(), wl.data(), rl.data(), 0.25f, u.data());
        const size_t dw = bits_differ(sm.data(), sc.data(), sc.size());
        // norms: double-float (hi+lo fp32) reductions + a Newton-refined rsqrt reproduce the
        // CPU's f64 accumulation; allow (and report) a rare 1-ulp final rounding difference
        CHECK(er.max_rel < 1e-6 && dw == 0);
        std::printf("    wide_read_norm S%d D%-4d: %zu/%zu elements differ in bits (max rel %.1e); wide_write: %zu differ\n", S, D,
                    dr, oc.size(), er.max_rel, dw);
        // dense-wide round: two reads of the same streams in one op == the two single reads, bitwise
        const std::vector<float> lg2 = G.vec(size_t(S)), nw2 = G.vec(size_t(D), 0.2f);
        std::vector<float> a1(oc.size()), b1(oc.size()), a2(oc.size(), 9.f), b2(oc.size(), 9.f), ac(oc.size()), bc(oc.size());
        mtl->wide_read_norm(n, S, D, st.data(), lg.data(), nw.data(), 1e-5f, a1.data());
        mtl->wide_read_norm(n, S, D, st.data(), lg2.data(), nw2.data(), 1e-5f, b1.data());
        mtl->wide_read_norm2(n, S, D, st.data(), 1e-5f, lg.data(), nw.data(), a2.data(), lg2.data(), nw2.data(), b2.data());
        cpu->wide_read_norm2(n, S, D, st.data(), 1e-5f, lg.data(), nw.data(), ac.data(), lg2.data(), nw2.data(), bc.data());
        const size_t d2 = bits_differ(a2.data(), a1.data(), a1.size()) + bits_differ(b2.data(), b1.data(), b1.size());
        CHECK(d2 == 0 && cmp(b2, bc).max_rel < 1e-6 && cmp(a2, ac).max_rel < 1e-6);
        std::printf("    wide_read_norm2 (one dispatch) vs two wide_read_norm: %zu/%zu elements differ in bits\n", d2, 2 * a1.size());
    }
    {
        const int n = 6, D = 128;
        const std::vector<float> x = G.vec(size_t(n) * D, 3.f), w = G.vec(size_t(D)), b = G.vec(size_t(D));
        std::vector<float> c1(x.size()), m1(x.size()), c2(x.size()), m2(x.size()), c3(x.size()), m3(x.size());
        cpu->rmsnorm(n, D, x.data(), w.data(), 1e-6f, c1.data());
        mtl->rmsnorm(n, D, x.data(), w.data(), 1e-6f, m1.data());
        cpu->rmsnorm(n, D, x.data(), nullptr, 1e-6f, c2.data());
        mtl->rmsnorm(n, D, x.data(), nullptr, 1e-6f, m2.data());
        cpu->layer_norm(n, D, x.data(), w.data(), b.data(), 1e-5f, c3.data());
        mtl->layer_norm(n, D, x.data(), w.data(), b.data(), 1e-5f, m3.data());
        const Err e1 = cmp(m1, c1), e2 = cmp(m2, c2), e3 = cmp(m3, c3);
        CHECK(e1.max_rel < 1e-6 && e2.max_rel < 1e-6 && e3.max_rel < 1e-6);
        std::printf("    rmsnorm (w / no w) %zu+%zu, layer_norm %zu of %zu elements differ in bits (max rel %.1e %.1e %.1e)\n",
                    bits_differ(m1.data(), c1.data(), c1.size()), bits_differ(m2.data(), c2.data(), c2.size()),
                    bits_differ(m3.data(), c3.data(), c3.size()), c1.size(), e1.max_rel, e2.max_rel, e3.max_rel);
    }
    {
        // perf-prefetch-mtp round: rmsnorm_strided (one dispatch over the MTP input's strided
        // [embed ; h] halves) == one rmsnorm(1, D) per row, bitwise -- in place and out of place,
        // with and without w; the untouched other half keeps its bits; ~ the CPU reference.
        const int n = 7, D = 128;
        const size_t S2 = 2 * size_t(D);
        const std::vector<float> x = G.vec(size_t(n) * S2, 3.f), w = G.vec(size_t(D));
        size_t bad = 0;
        double rel = 0;
        for (int has_w = 0; has_w < 2; ++has_w)
            for (size_t half = 0; half < 2; ++half) {
                const float* wp = has_w ? w.data() : nullptr;
                std::vector<float> ref = x, got = x, cpu_ref = x, oref(x.size(), 7.f), ogot(x.size(), 7.f);
                for (int t = 0; t < n; ++t) {
                    float* r = ref.data() + size_t(t) * S2 + half * size_t(D);
                    mtl->rmsnorm(1, D, r, wp, 1e-6f, r);
                    mtl->rmsnorm(1, D, x.data() + size_t(t) * S2 + half * size_t(D), wp, 1e-6f,
                                 oref.data() + size_t(t) * S2 + half * size_t(D));
                }
                mtl->rmsnorm_strided(n, D, S2, got.data() + half * size_t(D), wp, 1e-6f, got.data() + half * size_t(D));
                mtl->rmsnorm_strided(n, D, S2, x.data() + half * size_t(D), wp, 1e-6f, ogot.data() + half * size_t(D));
                cpu->rmsnorm_strided(n, D, S2, cpu_ref.data() + half * size_t(D), wp, 1e-6f, cpu_ref.data() + half * size_t(D));
                bad += bits_differ(got.data(), ref.data(), ref.size()) + bits_differ(ogot.data(), oref.data(), oref.size());
                rel = std::max(rel, cmp(got, cpu_ref).max_rel);
            }
        CHECK(bad == 0 && rel < 1e-6);
        std::printf("    rmsnorm_strided (stride 2D, both halves, w / no w, in place + out of place) vs per-row rmsnorm: "
                    "%zu elements differ in bits; vs CPU max rel %.1e\n", bad, rel);
    }
    {
        const size_t N = 3000;
        const std::vector<float> a = G.vec(N, 4.f), b = G.vec(N);
        std::vector<float> hc = a, hm = a, oc(N), om(N);
        cpu->ffn_act(N, 16.f, hc.data());
        mtl->ffn_act(N, 16.f, hm.data());
        cpu->add(N, a.data(), b.data(), oc.data());
        mtl->add(N, a.data(), b.data(), om.data());
        const Err ea = cmp(hm, hc);
        const size_t da = bits_differ(om.data(), oc.data(), N);
        CHECK(ea.max_rel < kTolOp && da == 0);
        std::printf("    ffn_act (ClampedReLU2, clamp 16): rel err %.1e (%zu/%zu differ in bits); add: %zu differ\n", ea.max_rel,
                    bits_differ(hm.data(), hc.data(), N), N, da);
    }
    {
        // Production top-10 shape, then a divisible call count with unequal
        // per-token lengths. Both paths must preserve floating point order.
        const int n = 64, L = 768, NC = n * 10;
        std::vector<int32_t> tok(NC);
        for (int i = 0; i < NC; ++i) tok[size_t(i)] = (17 * i) % n;
        const std::vector<float> wt = G.vec(size_t(NC)), ys = G.vec(size_t(NC) * L);
        std::vector<float> rc(size_t(n) * L), rm(rc.size());
        for (int pass = 0; pass < 2; ++pass) {
            if (pass) tok[0] = tok[1];
            cpu->moe_combine(n, L, NC, tok.data(), wt.data(), ys.data(), rc.data());
            mtl->moe_combine(n, L, NC, tok.data(), wt.data(), ys.data(), rm.data());
            CHECK(bits_differ(rm.data(), rc.data(), rc.size()) == 0);
        }
    }
    {
        const int n = 4, L = 32, NC = 13;
        Rng r(3);
        std::vector<int32_t> tok(NC);
        for (int32_t& t : tok) t = int32_t(r.next() % uint64_t(n - 1));   // token n-1 gets no call -> must be 0
        const std::vector<float> wt = G.vec(size_t(NC)), ys = G.vec(size_t(NC) * L);
        std::vector<float> rc(size_t(n) * L, 7.f), rm(rc.size(), 7.f);
        cpu->moe_combine(n, L, NC, tok.data(), wt.data(), ys.data(), rc.data());
        mtl->moe_combine(n, L, NC, tok.data(), wt.data(), ys.data(), rm.data());
        bool zero = true;
        for (int i = 0; i < L; ++i) zero &= rm[size_t((n - 1) * L + i)] == 0.f;
        const size_t d = bits_differ(rm.data(), rc.data(), rc.size());
        CHECK(d == 0 && zero);
        std::printf("    moe_combine %d calls -> %d tokens (call order kept): %zu/%zu differ in bits; uncalled token zeroed: %s\n", NC,
                    n, d, rc.size(), zero ? "yes" : "NO");
    }
}

static void test_deferred() {
    auto mtl = make_backend(BackendKind::Metal, metal_opts());
    Gauss G(23);
    const size_t N = 4096;
    Pages pg(4 * N * 4);
    float* a = reinterpret_cast<float*>(pg.p);
    float *b = a + N, *o1 = b + N, *o2 = o1 + N;
    const std::vector<float> av = G.vec(N), bv = G.vec(N);
    std::memcpy(a, av.data(), N * 4);
    std::memcpy(b, bv.data(), N * 4);
    mtl->register_region(pg.p, pg.n);
    mtl->set_deferred(true);
    CHECK(mtl->deferred());
    const Backend::BatchStats s0 = mtl->batch_stats();
    // chain of 3 ops on registered memory: o1 = a + b; o2 = o1 + b; o1 = o2 + a (WAR on o1)
    mtl->add(N, a, b, o1);
    mtl->add(N, o1, b, o2);
    mtl->add(N, o2, a, o1);
    const bool pending = o1[0] == 0.f && o2[N - 1] == 0.f;   // not committed yet -> nothing ran
    const uint64_t t1 = mtl->submit();
    mtl->wait(t1);
    bool ok = true;
    for (size_t i = 0; i < N; ++i) {
        const float x1 = av[i] + bv[i], x2 = x1 + bv[i], x3 = x2 + av[i];
        ok &= o2[i] == x2 && o1[i] == x3;
    }
    const Backend::BatchStats s1 = mtl->batch_stats();
    // a staged (unregistered) output is written before the op returns, even when deferred
    std::vector<float> host(N);
    mtl->add(N, a, b, host.data());
    bool staged = true;
    for (size_t i = 0; i < N; ++i) staged &= host[i] == av[i] + bv[i];
    const uint64_t t2 = mtl->submit(), t3 = mtl->submit();
    mtl->wait(t3);
    // register_const: snapshot of immutable host data == staging it per call
    std::vector<float> w = G.vec(256), xr = G.vec(256 * 3), r1(xr.size()), r2(xr.size());
    mtl->set_deferred(false);
    mtl->rmsnorm(3, 256, xr.data(), w.data(), 1e-6f, r1.data());
    mtl->register_const(w.data(), w.size() * 4);
    mtl->rmsnorm(3, 256, xr.data(), w.data(), 1e-6f, r2.data());
    CHECK(pending && ok && staged && t2 > t1 && t3 >= t2 && r1 == r2);
    CHECK(s1.ops - s0.ops == 3 && s1.command_buffers - s0.command_buffers == 1 && s1.waits - s0.waits == 1);
    std::printf("    deferred: 3 dependent ops on registered memory -> 1 command buffer, 1 wait; outputs untouched before\n"
                "    submit/wait %s, correct after %s; staged output visible on return %s; tickets %llu < %llu <= %llu;\n"
                "    register_const snapshot == per-call staging %s\n",
                pending ? "yes" : "NO", ok ? "yes" : "NO", staged ? "yes" : "NO", (unsigned long long)t1,
                (unsigned long long)t2, (unsigned long long)t3, r1 == r2 ? "yes" : "NO");
    // batched experts (one dispatch for all calls: spans in one buffer, x / y in one buffer each)
    // == the per-call path (x split over two regions), bitwise
    {
        const int H = 64, L = 32, NC = 12;
        ExpertShape es;
        es.hidden = H; es.latent = L; es.clamp = 16.f;
        es.w1 = 0; es.w1s = uint64_t(H * L / 2); es.w2 = 2048; es.w2s = es.w2 + uint64_t(L * H / 2);
        const size_t span = 4096;
        Pages arena(span * 3), xs(size_t(NC) * L * 4), xs2(size_t(NC) * L * 4), ys(size_t(NC) * L * 4 * 2);
        Rng r(9);
        for (size_t i = 0; i < arena.n; ++i) arena.p[i] = uint8_t(r.next());
        for (int e = 0; e < 3; ++e) {
            uint8_t* sp = arena.p + size_t(e) * span;
            for (int i = 0; i < H * L / 32; ++i) sp[size_t(es.w1s) + size_t(i)] = uint8_t(122 + r.next() % 4);
            for (int i = 0; i < L * H / 32; ++i) sp[size_t(es.w2s) + size_t(i)] = uint8_t(122 + r.next() % 4);
        }
        const std::vector<float> x = G.vec(size_t(NC) * L);
        std::memcpy(xs.p, x.data(), x.size() * 4);
        std::memcpy(xs2.p, x.data(), x.size() * 4);
        for (Pages* pp : {&arena, &xs, &xs2, &ys}) mtl->register_region(pp->p, pp->n);
        float* y1 = reinterpret_cast<float*>(ys.p);
        float* y2 = y1 + size_t(NC) * L;
        std::vector<ExpertCall> c1, c2;
        for (int i = 0; i < NC; ++i) {
            const uint8_t* sp = arena.p + size_t(i % 3) * span;
            c1.push_back({sp, reinterpret_cast<float*>(xs.p) + size_t(i) * L, y1 + size_t(i) * L});
            c2.push_back({sp, reinterpret_cast<float*>((i % 2 ? xs2 : xs).p) + size_t(i) * L, y2 + size_t(i) * L});
        }
        const auto d0 = mtl->batch_stats();
        mtl->experts(es, c1.data(), NC);
        const auto d1 = mtl->batch_stats();
        mtl->experts(es, c2.data(), NC);
        const auto d2 = mtl->batch_stats();
        std::vector<float> yc(size_t(NC) * L);
        auto cpu = make_cpu_backend();
        std::vector<ExpertCall> cc = c1;
        for (int i = 0; i < NC; ++i) cc[size_t(i)].y = yc.data() + size_t(i) * L;
        cpu->experts(es, cc.data(), NC);
        const bool bit = same_bits(y1, y2, size_t(NC) * L * 4);
        const Err e = cmp(y1, yc.data(), yc.size());
        CHECK(d1.dispatches - d0.dispatches == 3 && d2.dispatches - d1.dispatches == 3 * NC && bit && e.max_rel < kTolOp);
        std::printf("    experts %d calls: batched path %llu dispatches, per-call path %llu; outputs bitwise equal %s; vs cpu %.1e\n",
                    NC, (unsigned long long)(d1.dispatches - d0.dispatches), (unsigned long long)(d2.dispatches - d1.dispatches),
                    bit ? "yes" : "NO", e.max_rel);
    }
}


// =====================================================================================
// 1c. prefill batching (lever 5): token-tiled dense projections, grouped experts, arena
//     waves -- all bitwise the per-token / per-call paths
// =====================================================================================
// =====================================================================================
// spec-decode round: shuffle-wide small-n dense kernels + the GPU copy op
// =====================================================================================
// dense_matmul_{bf16,fp8}_sw* must be BITWISE the per-token kernel for every n they serve
// (1..8), including the column tail past the last 128-block, a partial last row pair (fp8
// computes 2 rows per simdgroup), every fp8 scale layout and all 256 e4m3 codes (the
// half-based decode, NaN codes included). Backend::copy is ordered with the queued ops.
static void test_sw_dense() {
    BackendOptions all = metal_opts(), off = metal_opts();
    all.sw_dense_min = 1;
    off.sw_dense_min = 0;
    off.tile_dense = false;
    auto ma = make_backend(BackendKind::Metal, all), mo = make_backend(BackendKind::Metal, off);
    auto cpu = make_cpu_backend();
    CHECK(ma->sw_dense_min() == 1 && mo->sw_dense_min() == 0);
    Gauss G(91);
    int cases = 0, bitwise = 0;
    Err e;
    for (const int C : {128, 160, 260, 3072 / 4}) {
        for (const int R : {137, 64}) {
            std::vector<uint8_t> w16(size_t(R) * C * 2), codes(size_t(R) * C);
            std::vector<float> sc(size_t(R) * (C / 4)), srow(static_cast<size_t>(R)), sten{0.0078125f};
            for (size_t i = 0; i < size_t(R) * C; ++i) {
                const uint16_t h = ref::f32_to_bf16(G() * 0.1f);
                std::memcpy(&w16[2 * i], &h, 2);
            }
            float blk[4];
            for (int r = 0; r < R; ++r) {
                srow[size_t(r)] = std::ldexp(1.f, -8 + r % 5);
                for (int b = 0; b < C / 4; ++b) {
                    for (float& x : blk) x = G() * 0.1f;
                    sc[size_t(r * (C / 4) + b)] = ref::quantize_group(blk, 4, codes.data() + r * C + b * 4);
                }
            }
            const std::vector<ref::DenseW> Ws = {
                {w16.data(), ref::WDType::BF16, R, C, nullptr, 1, 1},
                {codes.data(), ref::WDType::F8E4M3, R, C, sc.data(), R, C / 4},
                {codes.data(), ref::WDType::F8E4M3, R, C, srow.data(), R, 1},
                {codes.data(), ref::WDType::F8E4M3, R, C, sten.data(), 1, 1},
            };
            for (int n = 1; n <= 9; ++n) {
                const std::vector<float> X = G.vec(size_t(n) * C);
                for (const ref::DenseW& W : Ws) {
                    std::vector<float> ya(size_t(n) * R, 9.f), yo(ya.size(), 7.f), yc(ya.size());
                    ma->matmul(W, X.data(), n, ya.data());
                    mo->matmul(W, X.data(), n, yo.data());
                    cpu->matmul(W, X.data(), n, yc.data());
                    ++cases;
                    bitwise += same_bits(ya.data(), yo.data(), ya.size() * 4);
                    e.merge(cmp(ya.data(), yc.data(), yc.size()));
                }
            }
        }
    }
    CHECK(bitwise == cases && e.max_rel < kTolOp);
    // every e4m3 code (incl. -0, subnormals, the max and both NaN codes) through both the
    // shuffle path (column 0 of a 128-block) and the tail path (C = 4: no whole block)
    int codes_ok = 0;
    for (const int C : {128, 4}) {
        const int R = 256;
        std::vector<uint8_t> w(size_t(R) * C, 0);
        for (int r = 0; r < R; ++r) w[size_t(r) * C] = uint8_t(r);
        const std::vector<float> one{1.f};
        const ref::DenseW W{w.data(), ref::WDType::F8E4M3, R, C, one.data(), 1, 1};
        for (const int n : {1, 3}) {
            std::vector<float> X(size_t(n) * C, 0.f);
            for (int t = 0; t < n; ++t) X[size_t(t) * C] = float(t + 1);
            std::vector<float> ya(size_t(n) * R), yo(ya.size());
            ma->matmul(W, X.data(), n, ya.data());
            mo->matmul(W, X.data(), n, yo.data());
            codes_ok += same_bits(ya.data(), yo.data(), ya.size() * 4);
        }
    }
    CHECK(codes_ok == 4);
    // Backend::copy: deferred, ordered after a queued op that writes the source, before one that
    // reads the destination; plus the unaligned host fallback.
    {
        std::vector<float> a(4096), b(4096, 0.f), c(4096, 0.f);
        PageArena pa(1 << 20);
        float* ra = pa.make<float>(4096);
        float* rb = pa.make<float>(4096);
        float* rc = pa.make<float>(4096);
        pa.on_chunk([&](void* base, size_t len) { ma->register_region(base, len); });
        const std::vector<float> x = G.vec(4096), y = G.vec(4096);
        std::copy(x.begin(), x.end(), ra);
        std::fill(rb, rb + 4096, 0.f);
        ma->set_deferred(true);
        ma->add(4096, ra, ra, ra);            // ra = 2x   (queued)
        ma->copy(rb, ra, 4096 * 4);           // rb = ra   (queued, after the add)
        std::copy(y.begin(), y.end(), rc);
        ma->add(4096, rb, rc, rc);            // rc = rb + y
        ma->wait(ma->submit());
        ma->set_deferred(false);
        bool ok = true;
        for (size_t i = 0; i < 4096; ++i) ok &= rb[i] == x[i] + x[i] && rc[i] == (x[i] + x[i]) + y[i];
        std::vector<uint8_t> src(1000), dst(1000, 0);
        for (size_t i = 0; i < src.size(); ++i) src[i] = uint8_t(i * 7);
        ma->copy(dst.data() + 1, src.data() + 3, 997);   // unaligned, unregistered: host fallback
        ok &= std::memcmp(dst.data() + 1, src.data() + 3, 997) == 0 && dst[0] == 0;
        CHECK(ok);
        std::printf("    Backend::copy: deferred + ordered between dependent ops, unaligned fallback: %s\n", ok ? "ok" : "WRONG");
    }
    std::printf("    shuffle-wide dense (sw) vs per-token kernel: %d/%d cases bitwise (bf16 + fp8 x3 scale layouts, "
                "C in {128,160,260,768} (tails), R in {137,64}, n = 1..9); vs cpu %.1e; all 256 fp8 codes "
                "(block + tail path, n 1/3) bitwise: %d/4\n", bitwise, cases, e.max_rel, codes_ok);
}

static void test_prefill_batching() {
    auto cpu = make_cpu_backend();
    BackendOptions off = metal_opts();
    off.tile_dense = false;
    off.group_experts = false;
    off.sw_dense_min = 0;          // the per-token kernel for every n (sw kernels: test_sw_dense)
    auto mt = make_backend(BackendKind::Metal, metal_opts()), mp = make_backend(BackendKind::Metal, off);
    Gauss G(77);
    // ---- (a) token-tiled dense matmul == per-token kernel, bitwise, every dtype / tile edge --
    {
        const int R = 136, C = 160;
        std::vector<uint8_t> w16(size_t(R) * C * 2), w32(size_t(R) * C * 4), codes(size_t(R) * C);
        std::vector<float> sc(size_t(R) * (C / 32)), srow(static_cast<size_t>(R)), sten{0.0078125f};
        for (size_t i = 0; i < size_t(R) * C; ++i) {
            const uint16_t h = ref::f32_to_bf16(G() * 0.1f);
            std::memcpy(&w16[2 * i], &h, 2);
            const float f = G() * 0.1f;
            std::memcpy(&w32[4 * i], &f, 4);
        }
        float blk[32];
        for (int r = 0; r < R; ++r) {
            srow[size_t(r)] = std::ldexp(1.f, -8 + r % 5);
            for (int b = 0; b < C / 32; ++b) {
                for (float& x : blk) x = G() * 0.1f;
                sc[size_t(r * (C / 32) + b)] = ref::quantize_group(blk, 32, codes.data() + r * C + b * 32);
            }
        }
        const std::vector<ref::DenseW> Ws = {
            {w16.data(), ref::WDType::BF16, R, C, nullptr, 1, 1},
            {w32.data(), ref::WDType::F32, R, C, nullptr, 1, 1},
            {codes.data(), ref::WDType::F8E4M3, R, C, sc.data(), R, C / 32},
            {codes.data(), ref::WDType::F8E4M3, R, C, srow.data(), R, 1},
            {codes.data(), ref::WDType::F8E4M3, R, C, sten.data(), 1, 1},
        };
        int cases = 0, bitwise = 0;
        Err e;
        for (int n : {1, 2, 7, 8, 9, 17, 64}) {
            const std::vector<float> X = G.vec(size_t(n) * C);
            for (const ref::DenseW& W : Ws) {
                std::vector<float> yt(size_t(n) * R, 9.f), yp(yt.size(), 7.f), yc(yt.size());
                mt->matmul(W, X.data(), n, yt.data());
                mp->matmul(W, X.data(), n, yp.data());
                cpu->matmul(W, X.data(), n, yc.data());
                ++cases;
                bitwise += same_bits(yt.data(), yp.data(), yt.size() * 4);
                e.merge(cmp(yt.data(), yc.data(), yc.size()));
            }
        }
        CHECK(bitwise == cases && e.max_rel < kTolOp);
        std::printf("    tiled dense matmul (8 tok / weight read) vs per-token kernel: %d/%d cases bitwise "
                    "(bf16/f32/fp8 x3 scales, n in {1,2,7,8,9,17,64}); vs cpu %.1e\n", bitwise, cases, e.max_rel);
    }
    // ---- (b) grouped experts == batched per-call kernel, bitwise; groups cross the 8-tile ----
    {
        const int H = 64, L = 32;
        ExpertShape es;
        es.hidden = H; es.latent = L; es.clamp = 16.f;
        es.w1 = 0; es.w1s = uint64_t(H * L / 2); es.w2 = 2048; es.w2s = es.w2 + uint64_t(L * H / 2);
        const size_t span = 4096;
        // {1,2,2,1}: tile 2; {1,3,4,2}: tile 4 (verify-sized unions); the last crosses the 8-tile.
        const int kMaxE = 6, kMaxNC = 40;
        Pages arena(span * kMaxE), xs(size_t(kMaxNC) * L * 4), ys(size_t(kMaxNC) * L * 4 * 2);
        for (Backend* b : {mt.get(), mp.get()})
            for (Pages* pp : {&arena, &xs, &ys}) b->register_region(pp->p, pp->n);
        for (const std::vector<int>& group : std::vector<std::vector<int>>{{1, 2, 2, 1}, {1, 3, 4, 2}, {1, 3, 8, 9, 17, 2}}) {
        int NC = 0;
        for (int g : group) NC += g;
        CHECK(NC <= kMaxNC && int(group.size()) <= kMaxE);
        Rng r(11);
        for (size_t i = 0; i < arena.n; ++i) arena.p[i] = uint8_t(r.next());
        for (size_t e = 0; e < group.size(); ++e) {
            uint8_t* sp = arena.p + e * span;
            for (int i = 0; i < H * L / 32; ++i) sp[size_t(es.w1s) + size_t(i)] = uint8_t(122 + r.next() % 4);
            for (int i = 0; i < L * H / 32; ++i) sp[size_t(es.w2s) + size_t(i)] = uint8_t(122 + r.next() % 4);
        }
        const std::vector<float> x = G.vec(size_t(NC) * L);
        std::memcpy(xs.p, x.data(), x.size() * 4);
        float* y1 = reinterpret_cast<float*>(ys.p);
        float* y2 = y1 + size_t(NC) * L;
        std::vector<ExpertCall> c1, c2, cc;
        std::vector<float> yc(size_t(NC) * L);
        int c = 0;
        Rng tr(5);
        for (size_t e = 0; e < group.size(); ++e)
            for (int k = 0; k < group[e]; ++k, ++c) {
                const float* xi = reinterpret_cast<float*>(xs.p) + size_t(tr.next() % uint64_t(NC)) * L;   // any token's latent
                c1.push_back({arena.p + e * span, xi, y1 + size_t(c) * L});
                c2.push_back({arena.p + e * span, xi, y2 + size_t(c) * L});
                cc.push_back({arena.p + e * span, xi, yc.data() + size_t(c) * L});
            }
        const auto d0 = mt->batch_stats();
        mt->experts(es, c1.data(), NC);
        const auto d1 = mt->batch_stats();
        mp->experts(es, c2.data(), NC);
        cpu->experts(es, cc.data(), NC);
        const bool bit = same_bits(y1, y2, size_t(NC) * L * 4);
        const Err e = cmp(y1, yc.data(), yc.size());
        CHECK(bit && e.max_rel < kTolOp && d1.dispatches - d0.dispatches == 3);
        int mg = 0;
        for (int g : group) mg = std::max(mg, g);
        std::printf("    grouped experts: %d calls in %zu experts (max group %d, tile %d) -> 3 dispatches; == batched per-call "
                    "kernel bitwise %s; vs cpu %.1e\n", NC, group.size(), mg, mg <= 2 ? 2 : mg <= 4 ? 4 : 8, bit ? "yes" : "NO",
                    e.max_rel);
        }
    }
    // ---- (c) model: arena waves (tiny arena, async IO) == big arena == waves off == kernels off --
    {
        const std::string dir = dir_of("model");
        WeightStore ws(dir);
        const ModelParams p = ModelParams::load(dir + "/params.json");
        const int V = p.vocab_size;
        const std::vector<int32_t> prompt = make_prompt(90, 123, V);   // chunks of 64 + 26
        // Teacher-forced on the CPU's greedy transcript (as in test_end_to_end), so one argmax
        // flip cannot make the transcripts diverge.
        std::vector<int32_t> forced;
        auto trace = [&](EngineConfig c, NemoModel** keep, std::unique_ptr<NemoModel>& hold) {
            hold = std::make_unique<NemoModel>(ws, dir, p, c);
            if (keep) *keep = hold.get();
            std::vector<std::vector<float>> out;
            NemoModel& m = *hold;
            m.reset(0);
            out.push_back(m.prefill(prompt, 0));
            const bool record = forced.empty();
            for (int i = 0; i < 6; ++i) {
                if (record) forced.push_back(argmax(out.back().data(), V));
                out.push_back(m.decode_step(0, forced[size_t(i)]));
            }
            return out;
        };
        EngineConfig big = cfg_of(BackendKind::Metal, 64);
        EngineConfig tiny = big;
        tiny.arena_budget = 6ull * 16384;   // 6 slots < a chunk's union (16 experts) -> several waves per layer
        tiny.io_threads = 2;                // async reads: the lookahead prefetch is in flight between waves
        EngineConfig nowave = big;
        nowave.expert_waves = false;
        EngineConfig plain = big;
        plain.expert_waves = false;
        plain.backend_opts.tile_dense = false;
        plain.backend_opts.group_experts = false;
        plain.backend_opts.sw_dense_min = 0;
        std::unique_ptr<NemoModel> hb, ht, hn, hp, hc;
        NemoModel* mtiny = nullptr;
        const auto tc = trace(cfg_of(BackendKind::Cpu, 64), nullptr, hc);
        const auto tb = trace(big, nullptr, hb), tt = trace(tiny, &mtiny, ht), tn = trace(nowave, nullptr, hn),
                   tp = trace(plain, nullptr, hp);
        const bool same = tb == tt && tb == tn && tb == tp;
        Err e;
        int agree = 0;
        for (size_t i = 0; i < tb.size(); ++i) {
            e.merge(cmp(tb[i], tc[i]));
            agree += argmax(tb[i].data(), V) == argmax(tc[i].data(), V);
        }
        const ArenaStats st = mtiny->arena().stats();
        // Prefill (2 chunks, the batched kernels) vs CPU at the e2e tolerance. The decode steps
        // (n = 1: none of the new kernels; bits equal to the pre-change path, `plain`) drift
        // up to ~6e-2 on this trajectory -- the bf16-flip chaos of REPORT-batching.md section
        // 6, present before this change -- so they are reported, with argmax agreement asserted.
        const Err ep = cmp(tb[0], tc[0]);
        CHECK(same && ep.max_rel < kTolE2E && agree == int(tb.size()));
        CHECK(st.exhausted > 0 && st.io_errors == 0 && mtiny->arena().pinned_slots() == 0 &&
              mtiny->arena().check_invariants().empty() && hb->arena().pinned_slots() == 0);
        std::printf("    model (90-tok prompt, chunk 64, + 6 decode): logits bitwise equal across arena 48 slots / 6 slots "
                    "(async IO, %llu ids deferred to later waves) / waves off / waves+tiled+grouped off: %s;\n"
                    "      vs cpu: prefill logits %.1e (tol %.0e), all 7 steps %.1e (pre-existing decode drift), argmax %d/%zu\n",
                    (unsigned long long)st.exhausted, same ? "yes" : "NO", ep.max_rel, kTolE2E, e.max_rel, agree, tb.size());
        // (d) load-time residency: every registered region made resident once (Metal); CPU: none
        size_t bytes = 0;
        for (const auto& r : hb->residency()) bytes += r.bytes;
        CHECK(!hb->residency().empty() && bytes >= hb->arena().capacity_bytes() && hc->residency().empty());
        std::printf("    load residency: %zu regions, %.1f MB, %.1f ms (largest first: %.1f MB in %.2f ms); cpu: none\n",
                    hb->residency().size(), double(bytes) / 1e6,
                    [&] { double t = 0; for (const auto& r : hb->residency()) t += r.us; return t / 1000; }(),
                    double(hb->residency()[0].bytes) / 1e6, hb->residency()[0].us / 1000);
    }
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
    enum Op { Matmul, Gdp, GdpState, KvAppend, IdxAppend, Topk, Mqa, Experts, ReadNorm, Write, Norm, Act, Add, Combine, kOps };
    static const char* op_name(int o) {
        static const char* n[kOps] = {"matmul", "gdp_mixer y", "gdp_mixer state", "dsa_kv_append", "dsa_indexer_k_append",
                                      "dsa_indexer_topk", "dsa_sparse_mqa", "experts", "wide_read_norm", "wide_write",
                                      "rmsnorm/layer_norm", "ffn_act", "add", "moe_combine"};
        return n[o];
    }
    static bool glue(int o) { return o >= ReadNorm; }
    // elems / elems_diff: floats whose bits differ (glue ops)
    struct Stat { size_t calls = 0, mismatched_calls = 0, bytes_diff = 0, bytes = 0, elems = 0, elems_diff = 0; double max_rel = 0; long first_bad = -1; };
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
    // glue ops: same pattern (CPU result kept), plus a bit-difference count
    void wide_read_norm(int n, int S, int D, const float* xs, const float* lg, const float* w, float eps, float* out) override {
        std::vector<float> c(size_t(n) * size_t(D));
        cpu->wide_read_norm(n, S, D, xs, lg, w, eps, c.data());
        mtl->wide_read_norm(n, S, D, xs, lg, w, eps, out);
        keepg(ReadNorm, out, c);
    }
    void wide_write(int n, int S, int D, float* xs, const float* wl, const float* rl, float mf, const float* u) override {
        std::vector<float> c(xs, xs + size_t(n) * size_t(S) * size_t(D));
        cpu->wide_write(n, S, D, c.data(), wl, rl, mf, u);
        mtl->wide_write(n, S, D, xs, wl, rl, mf, u);
        keepg(Write, xs, c);
    }
    void rmsnorm(int n, int D, const float* x, const float* w, float eps, float* out) override {
        std::vector<float> c(size_t(n) * size_t(D));
        cpu->rmsnorm(n, D, x, w, eps, c.data());
        mtl->rmsnorm(n, D, x, w, eps, out);
        keepg(Norm, out, c);
    }
    void layer_norm(int n, int D, const float* x, const float* w, const float* b, float eps, float* out) override {
        std::vector<float> c(size_t(n) * size_t(D));
        cpu->layer_norm(n, D, x, w, b, eps, c.data());
        mtl->layer_norm(n, D, x, w, b, eps, out);
        keepg(Norm, out, c);
    }
    void ffn_act(size_t count, float clamp, float* h) override {
        std::vector<float> c(h, h + count);
        cpu->ffn_act(count, clamp, c.data());
        mtl->ffn_act(count, clamp, h);
        keepg(Act, h, c);
    }
    void add(size_t count, const float* a, const float* b, float* out) override {
        std::vector<float> c(count);
        cpu->add(count, a, b, c.data());
        mtl->add(count, a, b, out);
        keepg(Add, out, c);
    }
    void moe_combine(int n, int L, int nc, const int32_t* tok, const float* wt, const float* ys, float* r) override {
        std::vector<float> c(size_t(n) * size_t(L));
        cpu->moe_combine(n, L, nc, tok, wt, ys, c.data());
        mtl->moe_combine(n, L, nc, tok, wt, ys, r);
        keepg(Combine, r, c);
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
    void keepg(int op, float* m, const std::vector<float>& c) {
        Stat& s = st[op];
        s.elems += c.size();
        for (size_t i = 0; i < c.size(); ++i) s.elems_diff += std::memcmp(m + i, &c[i], 4) != 0;
        keep(op, m, c);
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
        else if (LockstepBackend::glue(o))
            std::printf("      %-22s %5zu calls, max rel err %.2e, %zu/%zu elements differ in bits, %zu calls >= %.0e\n",
                        LockstepBackend::op_name(o), s.calls, s.max_rel, s.elems_diff, s.elems, s.mismatched_calls, kTolOp);
        else
            std::printf("      %-22s %5zu calls, max rel err %.2e, %zu calls >= %.0e (first at call %ld)\n",
                        LockstepBackend::op_name(o), s.calls, s.max_rel, s.mismatched_calls, kTolOp, s.first_bad);
    }
    for (int o : {LockstepBackend::Matmul, LockstepBackend::Gdp, LockstepBackend::GdpState, LockstepBackend::Mqa,
                  LockstepBackend::Experts, LockstepBackend::ReadNorm, LockstepBackend::Write, LockstepBackend::Norm,
                  LockstepBackend::Act, LockstepBackend::Add, LockstepBackend::Combine})
        CHECK(ls->st[o].mismatched_calls == 0);
    for (int o = LockstepBackend::ReadNorm; o < LockstepBackend::kOps; ++o) CHECK(ls->st[o].calls > 0);
    // bitwise glue: pure elementwise / ordered sums with host-computed coefficients
    CHECK(ls->st[LockstepBackend::Write].elems_diff == 0 && ls->st[LockstepBackend::Add].elems_diff == 0 &&
          ls->st[LockstepBackend::Combine].elems_diff == 0);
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
    // perf-prefetch-mtp round: selective prefill prefetch on the deferred wave path (vote 2,
    // top-B 6, first-MoE, filter from 4 tokens: both prompt chunks 8 + 7 qualify) with demote
    // + an async reader: the same greedy transcript and last logits bitwise (IO scheduling only)
    {
        EngineConfig sc = cfg_of(BackendKind::Metal, 8);
        sc.prefetch_vote = 2;
        sc.prefetch_top_b = 6;
        sc.prefetch_vote_min_n = 4;
        sc.prefetch_first_moe = true;
        sc.demote_unused_prefetch = true;
        sc.io_threads = 3;
        sc.record_events = true;
        NemoModel ms(ws, dir, p, sc);
        const std::vector<float> lm(m.last_logits().begin(), m.last_logits().end());
        const std::vector<int32_t> gs = greedy(ms, 14);
        const bool lg_eq = same_bits(ms.last_logits().data(), lm.data(), size_t(V) * 4);
        const int l0 = ms.schedule().moe_tensor_ids.front();
        int pf0 = 0;
        for (const ArenaEvent& e : ms.events()) pf0 += e.layer == l0 && e.kind == ArenaEvent::Prefetch;
        ms.arena().wait_idle();
        const ArenaStats st = ms.arena().stats();
        CHECK(gs == gm && lg_eq && pf0 == 1);
        CHECK(ms.arena().pinned_slots() == 0 && ms.arena().check_invariants().empty() && st.exhausted == 0 && st.io_errors == 0);
        std::printf("    metal selective prefetch (vote 2, top-B 6, first-MoE, demote, async): greedy %s, last logits %s; "
                    "first-MoE prefetches %d; issued %llu wasted %llu\n",
                    gs == gm ? "==" : "!=", lg_eq ? "bitwise ==" : "DIFFER", pf0,                    (unsigned long long)st.prefetch_issued, (unsigned long long)st.prefetch_wasted);
    }
    // perf2-prefetch-budget: vote-ordered read budget on the deferred wave path (budget 2 / 3
    // alone, + vote 2 + top-B 6 + first-MoE + depth 2 + demote + async; filter from 4 tokens):
    // the same greedy transcript and last logits bitwise; budgeted calls vote-descending, reads per
    // (forward, layer) <= B; no pin survives.
    for (int variant = 0; variant < 3; ++variant) {
        EngineConfig sc = cfg_of(BackendKind::Metal, 8);
        sc.prefetch_budget = variant == 0 ? 2 : 3;
        sc.prefetch_vote_min_n = 4;
        if (variant >= 1) sc.io_threads = 3;
        if (variant == 2) {
            sc.prefetch_vote = 2;
            sc.prefetch_top_b = 6;
            sc.prefetch_first_moe = true;
            sc.prefetch_depth = 2;
            sc.demote_unused_prefetch = true;
        }
        sc.record_prefetch_calls = true;
        NemoModel ms(ws, dir, p, sc);
        const std::vector<float> lm(m.last_logits().begin(), m.last_logits().end());
        const std::vector<int32_t> gs = greedy(ms, 14);
        const bool lg_eq = same_bits(ms.last_logits().data(), lm.data(), size_t(V) * 4);
        ms.arena().wait_idle();
        const ArenaStats st = ms.arena().stats();
        bool order_ok = true, budget_ok = true;
        size_t budgeted = 0, dropped = 0;
        std::map<std::pair<uint64_t, int>, size_t> per;
        for (const PrefetchCall& pc : ms.prefetch_calls()) {
            budget_ok = budget_ok && pc.budgeted == (pc.n >= 4);
            if (!pc.budgeted) {
                order_ok = order_ok && std::is_sorted(pc.ids.begin(), pc.ids.end());
                continue;
            }
            ++budgeted;
            for (size_t i = 0; i + 1 < pc.ids.size(); ++i)
                order_ok = order_ok && (pc.votes[i] > pc.votes[i + 1] || (pc.votes[i] == pc.votes[i + 1] && pc.ids[i] < pc.ids[i + 1]));
            size_t& used = per[{pc.fwd, pc.layer}];
            used += pc.issued;
            budget_ok = budget_ok && used <= size_t(sc.prefetch_budget);
            dropped += pc.ids.size() - pc.kept.size();
        }
        CHECK(gs == gm && lg_eq && order_ok && budget_ok && budgeted > 0 && st.prefetch_over_budget == dropped);
        CHECK(ms.arena().pinned_slots() == 0 && ms.arena().check_invariants().empty() && st.exhausted == 0 && st.io_errors == 0);
        std::printf("    metal prefetch budget %d%s: greedy %s, last logits %s; %zu budgeted calls, %zu targets dropped; "
                    "issued %llu\n",
                    sc.prefetch_budget, variant == 2 ? " + vote 2 + top-B 6 + first-MoE + depth 2 + demote + async"
                                        : variant == 1 ? " + async" : "",
                    gs == gm ? "==" : "!=", lg_eq ? "bitwise ==" : "DIFFER", budgeted, dropped,
                    (unsigned long long)st.prefetch_issued);
    }
    // Arena replacement policy is IO scheduling only (REPORT-perf-arena-slru.md): SLRU on the Metal
    // waves path, at the test budget and at a reuse-heavy 240 slots -> the same greedy transcript.
    for (uint64_t slots : {uint64_t(48), uint64_t(240)}) {
        EngineConfig sc = cfg_of(BackendKind::Metal, 8);
        sc.arena_budget = slots * 16384;
        sc.arena_policy = ArenaPolicy::Slru;
        sc.arena_slru_protected = 0.5;
        NemoModel ms(ws, dir, p, sc);
        const std::vector<int32_t> gs = greedy(ms, 14);
        const ArenaStats ast = ms.arena().stats();
        CHECK(gs == gm && ms.arena().check_invariants().empty() && ms.arena().pinned_slots() == 0 && ast.exhausted == 0);
        if (slots == 240) CHECK(ast.seg_promotions > 0);
        std::printf("    slru 0.5 @ %llu slots on metal: greedy transcript %s; misses %llu, promotions %llu\n",
                    (unsigned long long)slots, gs == gm ? "== lru" : "!= LRU", (unsigned long long)ast.misses,
                    (unsigned long long)ast.seg_promotions);
    }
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
        // deferred forward: expert pins are held until a later wait covers their dispatch,
        // and the forward ends with sync_all() -> none may survive it
        CHECK(m.arena().pinned_slots() == 0 && m.backend().deferred());
        std::printf("    metal forward: prefetch(N+1) before fetch(N+1) for %d/%zu successor MoE layers; arena invariants clean;\n"
                    "    deferred backend %s, pinned slots after the forward %zu\n",
                    ordered, ids.size() - 1, m.backend().deferred() ? "yes" : "NO", m.arena().pinned_slots());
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
        CHECK(m.arena().pinned_slots() == 0 && m.arena().check_invariants().empty());
        std::printf("    sampled MTP on metal: seed (41,42) twice identical (%zu tok), (41,43) differs; rollback caches == fresh prefill\n",
                    a.size());
    }
    // (e) cache-only MTP rows (lever 2) on metal: start() catch-up + commit shape bitwise ==
    //     the old full per-row mtp_step + all-row prefill logits
    {
        const SamplerParams sp;
        CHECK(mtp_append_matches_mtp_step(m, prompt, sp));
        CHECK(mtp_append_kv_only_matches(m, prompt, sp));   // perf-prefetch-mtp: cache rows only
        CHECK(m.arena().pinned_slots() == 0 && m.arena().check_invariants().empty());
    }
    // (f) perf-prefetch-mtp round: chunk 32 -> MTP row batches of >= 16 rows (the tensor-unit
    //     projection threshold) through the full and the cache-rows-only path
    {
        NemoModel m32(ws, dir, p, cfg_of(BackendKind::Metal, 32));
        const std::vector<int32_t> lp = make_prompt(45, 37, V);
        const SamplerParams sp;
        CHECK(mtp_append_matches_mtp_step(m32, lp, sp));
        CHECK(mtp_append_kv_only_matches(m32, lp, sp));
        CHECK(m32.arena().pinned_slots() == 0 && m32.arena().check_invariants().empty());
    }
}

// --spec auto prefix resume on Metal (perf-prefix-auto): tests/auto_resume_check.hpp --
// resumed (paths a / b, after an interrupt) == a fresh Metal start, bitwise. Chunk 8 keeps
// every forward under the tensor-unit threshold (mma_dense_min 16), as the rollback checks
// above: with MMA prefill chunks, rows a decode step computed and rows a prefill chunk
// computes round differently on Metal, for the plain path's reuse as much as for auto's.
static void test_metal_auto_resume() {
    const std::string dir = dir_of("model");
    WeightStore ws(dir);
    const ModelParams p = ModelParams::load(dir + "/params.json");
    const int V = p.vocab_size;
    StopAtObserver stop;
    EngineConfig c = cfg_of(BackendKind::Metal, 8);
    c.gdp_prefix_bank = true;
    c.observer = &stop;
    NemoModel m(ws, dir, p, c);
    CHECK(m.has_mtp() && m.prefix_snapshots());
    CHECK(auto_resume_matches_fresh(m, make_prompt(20, 71, V), make_prompt(21, 72, V), &stop));
    CHECK(m.arena().pinned_slots() == 0 && m.arena().check_invariants().empty());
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
// 4b. lm-head readout (REPORT-lmhead.md): the vectorized BF16 kernel and the int8 head
// =====================================================================================
static std::vector<uint8_t> rand_bf16(Gauss& G, size_t n, float s) {
    std::vector<uint8_t> w(2 * n);
    for (size_t i = 0; i < n; ++i) {
        const uint16_t h = ref::f32_to_bf16(G() * s);
        std::memcpy(&w[2 * i], &h, 2);
    }
    return w;
}
static float bf16_at(const std::vector<uint8_t>& w, size_t i) { return ref::bf16_to_f32(uint16_t(w[2 * i] | (w[2 * i + 1] << 8))); }

static void test_lm_head_ops() {
    auto cpu = make_cpu_backend();
    auto mtl = make_backend(BackendKind::Metal, metal_opts());
    Gauss G(4242);
    auto run = [](Backend& be, const ref::DenseW& W, const float* X, int n) {
        std::vector<float> Y(size_t(n) * size_t(W.rows));
        be.matmul(W, X, n, Y.data());
        return Y;
    };
    // ---- quantizer properties (real dim 3072, group 128; plus a zero group, an outlier) ----
    {
        const int R = 37, C = 3072, Gp = 128;
        std::vector<uint8_t> w = rand_bf16(G, size_t(R) * C, 0.02f);
        std::fill(w.begin() + 2 * (5 * C + 256), w.begin() + 2 * (5 * C + 384), uint8_t(0));   // row 5, group 2: all zero
        const uint16_t big = ref::f32_to_bf16(3.f);
        std::memcpy(&w[2 * size_t(7 * C + 9)], &big, 2);                                       // row 7, group 0: outlier
        std::vector<int8_t> codes(size_t(R) * C), codes1(size_t(R) * C);
        std::vector<float> sc(size_t(R) * (C / Gp)), sc1(sc.size());
        ref::quantize_i8_rows(w.data(), R, C, Gp, codes.data(), sc.data());
        ref::quantize_i8_rows(w.data(), R, C, Gp, codes1.data(), sc1.data(), 1);   // single-threaded == threaded
        bool in_range = true, err_ok = true;
        double max_err_steps = 0;
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) {
                const size_t i = size_t(r) * C + size_t(c);
                const float s = sc[size_t(r) * (C / Gp) + size_t(c / Gp)];
                in_range &= codes[i] >= -127 && codes[i] <= 127;
                const double e = std::fabs(double(codes[i]) * s - bf16_at(w, i));
                if (s > 0) max_err_steps = std::max(max_err_steps, e / s);
                err_ok &= e <= s * (0.5 + 1e-5) + 1e-30;   // + the f32 rounding of w / s
            }
        const bool zero_ok = sc[size_t(5 * (C / Gp) + 2)] == 0.f &&
                             std::all_of(codes.begin() + 5 * C + 256, codes.begin() + 5 * C + 384, [](int8_t q) { return q == 0; });
        const bool outlier_ok = codes[size_t(7 * C + 9)] == 127 && sc[size_t(7 * (C / Gp))] == 3.f / 127.f;
        const bool det = codes == codes1 && sc == sc1;
        CHECK(in_range && err_ok && zero_ok && outlier_ok && det);
        std::printf("    quantize_i8_rows [%d x %d] group %d: codes in [-127,127] %s, |dequant - w| <= scale/2 %s (max %.3f steps), "
                    "zero group -> scale 0 %s, outlier -> code 127 %s, threads-invariant %s\n",
                    R, C, Gp, in_range ? "yes" : "NO", err_ok ? "yes" : "NO", max_err_steps, zero_ok ? "yes" : "NO",
                    outlier_ok ? "yes" : "NO", det ? "yes" : "NO");
    }
    // ---- kernels vs CPU at the real width: rows not a multiple of NSG, n = 1 / 3 / 8 / 11 ----
    {
        const int R = 4099, C = 3072, Gp = 128;
        Pages wp(size_t(R) * C * 2), cp(size_t(R) * C), sp(size_t(R) * (C / Gp) * 4), xp(size_t(16) * C * 4);
        for (Pages* pg : {&wp, &cp, &sp, &xp}) mtl->register_region(pg->p, pg->n);   // in place, like the model
        const std::vector<uint8_t> w = rand_bf16(G, size_t(R) * C, 0.02f);
        std::memcpy(wp.p, w.data(), w.size());
        ref::quantize_i8_rows(wp.p, R, C, Gp, reinterpret_cast<int8_t*>(cp.p), reinterpret_cast<float*>(sp.p));
        float* X = reinterpret_cast<float*>(xp.p);
        const std::vector<float> xv = G.vec(size_t(16) * C);
        std::copy(xv.begin(), xv.end(), X);
        ref::DenseW Wb{wp.p, ref::WDType::BF16, R, C, nullptr, 1, 1};
        ref::DenseW Wbw = Wb;
        Wbw.wide = true;
        const ref::DenseW Wi{cp.p, ref::WDType::I8, R, C, reinterpret_cast<const float*>(sp.p), R, C / Gp, true};
        Err eb, ei, eq, eplain;
        bool tok_inv = true;
        for (int n : {1, 3, 8, 11}) {
            const std::vector<float> cb = run(*cpu, Wb, X, n), mb = run(*mtl, Wbw, X, n), ci = run(*cpu, Wi, X, n), mi = run(*mtl, Wi, X, n);
            eb.merge(cmp(mb, cb));
            ei.merge(cmp(mi, ci));
            eq.merge(cmp(ci, cb));                         // quantization error itself (cpu int8 vs cpu bf16)
            eplain.merge(cmp(mb, run(*mtl, Wb, X, n)));    // wide vs plain kernel on Metal
            // multi-token pass (TB 8) == one token at a time (TB 1), bitwise, both dtypes
            for (int t = 0; t < n; ++t) {
                const std::vector<float> b1 = run(*mtl, Wbw, X + size_t(t) * C, 1), i1 = run(*mtl, Wi, X + size_t(t) * C, 1);
                tok_inv &= std::equal(b1.begin(), b1.end(), mb.begin() + long(t) * R) && std::equal(i1.begin(), i1.end(), mi.begin() + long(t) * R);
            }
        }
        CHECK(eb.max_rel < kTolOp && ei.max_rel < kTolOp && eplain.max_rel < kTolOp && tok_inv);
        CHECK(eq.l2 < 1e-2);
        std::printf("    readout kernels [%d x %d], n in {1,3,8,11}: bf16 wide vs cpu %.1e, wide vs plain metal %.1e, int8 metal vs cpu int8 %.1e "
                    "(tol %.0e); TB8 pass == per-token TB1 bitwise %s\n",
                    R, C, eb.max_rel, eplain.max_rel, ei.max_rel, kTolOp, tok_inv ? "yes" : "NO");
        std::printf("    int8 (group %d) vs bf16 weights, cpu: rel-L2 %.2e, max abs %.2e of |y| <= %.2f\n", Gp, eq.l2, eq.max_abs, eq.ref_max);
        // a staged (unregistered, heap) head: copied into scratch per call, same kernel and values
        const std::vector<uint8_t> wh(w);
        ref::DenseW Wh{wh.data(), ref::WDType::BF16, 64, C, nullptr, 1, 1, true};
        const Err es = cmp(run(*mtl, Wh, xv.data(), 2), run(*cpu, Wh, xv.data(), 2));
        CHECK(es.max_rel < kTolOp);
        // shape guard: I8 needs cols % 16 == 0 and a 16-multiple scale block
        bool threw = false;
        try {
            const ref::DenseW Wbad{cp.p, ref::WDType::I8, 8, 32, reinterpret_cast<const float*>(sp.p), 8, 4, true};
            run(*mtl, Wbad, X, 1);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
        std::printf("    staged bf16 head (heap) vs cpu %.1e; I8 with an 8-column scale block rejected %s\n", es.max_rel,
                    threw ? "yes" : "NO");
    }
}

static void test_lm_head_model() {
    const std::string dir = dir_of("model");
    WeightStore ws(dir);
    const ModelParams p = ModelParams::load(dir + "/params.json");
    const int V = p.vocab_size, STEPS = 16;
    const std::vector<int32_t> prompt = make_prompt(40, 77, V);   // == test_end_to_end: no bf16 flip in the trunk (seed 91 has one: ~6e-2 on both heads)
    EngineConfig ci = cfg_of(BackendKind::Cpu, 64), mi = cfg_of(BackendKind::Metal, 64);
    ci.lm_head = mi.lm_head = LmHead::Int8;
    NemoModel cpu_b(ws, dir, p, cfg_of(BackendKind::Cpu, 64)), mtl_b(ws, dir, p, cfg_of(BackendKind::Metal, 64));
    NemoModel cpu_i(ws, dir, p, ci), mtl_i(ws, dir, p, mi);
    CHECK(mtl_b.lm_head_weight().dt == "BF16" && mtl_b.lm_head_weight().wide && mtl_i.lm_head_weight().dt == "I8");
    CHECK(mtl_i.unconsumed_tensors().empty());
    // (a) the int8 head across backends: same tolerance as the BF16 end-to-end test
    const Trace tci = run_trace(cpu_i, 0, prompt, STEPS);
    const Trace tmi = run_trace(mtl_i, 0, prompt, STEPS, &tci.tokens);
    Err e_be;
    for (size_t i = 0; i < tci.logits.size(); ++i) e_be.merge(cmp(tmi.logits[i], tci.logits[i]));
    const Trace fci = run_trace(cpu_i, 1, prompt, STEPS), fmi = run_trace(mtl_i, 1, prompt, STEPS);
    // control: the bf16 head, same prompt, metal vs cpu (the trunk's own cross-backend error)
    const Trace tcb = run_trace(cpu_b, 0, prompt, STEPS);
    const Trace tmb = run_trace(mtl_b, 0, prompt, STEPS, &tcb.tokens);
    Err e_ctl;
    for (size_t i = 0; i < tcb.logits.size(); ++i) e_ctl.merge(cmp(tmb.logits[i], tcb.logits[i]));
    CHECK(e_be.max_rel < kTolE2E && fci.tokens == fmi.tokens);
    std::printf("    int8 head, metal vs cpu (teacher-forced): rel err %.2e rel-L2 %.2e (tol %.0e); bf16-head control %.2e / %.2e; "
                "free-running greedy transcript %s\n",
                e_be.max_rel, e_be.l2, kTolE2E, e_ctl.max_rel, e_ctl.l2, fci.tokens == fmi.tokens ? "identical" : "DIFFERS");
    // (b) int8 vs bf16 head on Metal, teacher-forced on the bf16 transcript: logits error and
    //     argmax flips; a flip is only allowed where the bf16 top-2 margin < 2 x max |error|.
    const Trace tb = run_trace(mtl_b, 0, prompt, STEPS);
    const Trace ti = run_trace(mtl_i, 0, prompt, STEPS, &tb.tokens);
    Err e_q;
    int agree = 0, explained = 0;
    double min_flip_margin = 1e30, max_abs_err = 0;
    for (size_t i = 0; i < tb.logits.size(); ++i) {
        const Err e = cmp(ti.logits[i], tb.logits[i]);
        e_q.merge(e);
        max_abs_err = std::max(max_abs_err, e.max_abs);
        const bool same = argmax(ti.logits[i].data(), V) == argmax(tb.logits[i].data(), V);
        agree += same;
        if (!same) {
            const double m = top2_margin(tb.logits[i].data(), V);
            min_flip_margin = std::min(min_flip_margin, m);
            explained += m <= 2 * e.max_abs;
        }
    }
    const int flips = int(tb.logits.size()) - agree;
    CHECK(e_q.l2 < 2e-2 && explained == flips);
    std::printf("    int8 vs bf16 head (metal, teacher-forced, %zu positions): logits rel-L2 %.2e, max abs %.2e of |logit| <= %.2f; "
                "argmax agrees %d/%zu",
                tb.logits.size(), e_q.l2, e_q.max_abs, e_q.ref_max, agree, tb.logits.size());
    if (flips) std::printf(" (flips only at near-ties: bf16 top-2 margin %.4f <= 2 x max abs err)", min_flip_margin);
    std::printf("\n");
    // (c) free-running greedy, int8 vs bf16: documented, not asserted (random-weight near-ties)
    const Trace fb = run_trace(mtl_b, 1, prompt, STEPS), fi = run_trace(mtl_i, 1, prompt, STEPS);
    size_t div = 0;
    while (div < fb.tokens.size() && fb.tokens[div] == fi.tokens[div]) ++div;
    if (div == fb.tokens.size()) {
        std::printf("    free-running greedy, int8 vs bf16 head: identical (%d tokens)\n", STEPS);
    } else {
        std::printf("    free-running greedy, int8 vs bf16 head: first divergence at token %zu/%d, bf16 top-2 margin there %.4f "
                    "(synthetic random lm head; documented, not asserted)\n",
                    div, STEPS, top2_margin(fb.logits[div].data(), V));
    }
    // (d) the bf16 head through the new kernel keeps the metal == cpu greedy transcript
    const Trace fcb = run_trace(cpu_b, 1, prompt, STEPS);
    CHECK(fcb.tokens == fb.tokens);
    std::printf("    bf16 head (wide kernel): metal greedy transcript %s cpu (%d tokens)\n", fcb.tokens == fb.tokens ? "==" : "!=", STEPS);
}

// =====================================================================================
// 4c. dense projections (REPORT-dense-quant.md): wide FP8 kernel, int8 fallback kernels,
//     the int8-quantized model
// =====================================================================================
static void test_dense_ops() {
    auto cpu = make_cpu_backend();
    auto mtl = make_backend(BackendKind::Metal, metal_opts());
    Gauss G(9191);
    auto run = [](Backend& be, const ref::DenseW& W, const float* X, int n) {
        std::vector<float> Y(size_t(n) * size_t(W.rows));
        be.matmul(W, X, n, Y.data());
        return Y;
    };
    // ---- (a) the fp16 decode of the wide fp8 kernel is exact for every e4m3 code -----------
    // Row r holds code r in column 0 (0x7f / 0xff, the NaN codes, never emitted by the
    // load-time encoder: zeroed), per-row pow2 scales 2^-12 .. 2^3; x = e_0.
    {
        const int R = 256, C = 32;
        Pages wp(size_t(R) * C), sp(size_t(R) * 4), xp(size_t(C) * 4);
        for (Pages* pg : {&wp, &sp, &xp}) mtl->register_region(pg->p, pg->n);
        float* sc = reinterpret_cast<float*>(sp.p);
        float* X = reinterpret_cast<float*>(xp.p);
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) wp.p[size_t(r) * C + size_t(c)] = uint8_t(G() > 0 ? 0x38 : 0xb8);   // +-1 filler
            wp.p[size_t(r) * C] = (r & 0x7f) == 0x7f ? 0 : uint8_t(r);
            sc[r] = std::ldexp(1.f, -12 + r % 16);
        }
        std::fill(X, X + C, 0.f);
        X[0] = 1.f;
        ref::DenseW W{wp.p, ref::WDType::F8E4M3, R, C, sc, R, 1, true};
        const std::vector<float> y = run(*mtl, W, X, 1);
        int exact = 0;
        for (int r = 0; r < R; ++r) exact += y[size_t(r)] == ref::fp8_e4m3_decode(wp.p[size_t(r) * C]) * sc[r];
        CHECK(exact == R);
        std::printf("    wide fp8 decode (via fp16 bits): %d/%d e4m3 codes exact (incl. all 14 subnormals and +-0)\n", exact, R);
    }
    // ---- (b) wide fp8 vs cpu / plain kernel at the real width, (1, 32) and per-row scales ----
    {
        const int R = 4099, C = 3072;
        Pages wp(size_t(R) * C), sp(size_t(R) * (C / 32) * 4), xp(size_t(16) * C * 4 + 64);
        for (Pages* pg : {&wp, &sp, &xp}) mtl->register_region(pg->p, pg->n);
        float* sc = reinterpret_cast<float*>(sp.p);
        std::vector<float> srow(static_cast<size_t>(R));
        float blk[32];
        for (int r = 0; r < R; ++r) {
            srow[size_t(r)] = std::ldexp(1.f, -9 + r % 5);
            for (int b = 0; b < C / 32; ++b) {
                for (float& x : blk) x = G() * 0.02f;
                sc[size_t(r) * (C / 32) + size_t(b)] = ref::quantize_group(blk, 32, wp.p + size_t(r) * C + size_t(b) * 32);
            }
        }
        float* X = reinterpret_cast<float*>(xp.p);
        const std::vector<float> xv = G.vec(size_t(16) * C);
        std::copy(xv.begin(), xv.end(), X);
        const ref::DenseW Wb{wp.p, ref::WDType::F8E4M3, R, C, sc, R, C / 32, true};
        const ref::DenseW Wr{wp.p, ref::WDType::F8E4M3, R, C, srow.data(), R, 1, true};
        Err ec, ep;
        bool tok_inv = true;
        for (const ref::DenseW& W : {Wb, Wr}) {
            ref::DenseW plain = W;
            plain.wide = false;
            for (int n : {1, 3, 8, 11}) {
                const std::vector<float> mw = run(*mtl, W, X, n);
                ec.merge(cmp(mw, run(*cpu, W, X, n)));
                ep.merge(cmp(mw, run(*mtl, plain, X, n)));
                for (int t = 0; t < n; ++t) {
                    const std::vector<float> y1 = run(*mtl, W, X + size_t(t) * C, 1);
                    tok_inv &= std::equal(y1.begin(), y1.end(), mw.begin() + long(t) * R);
                }
            }
        }
        CHECK(ec.max_rel < kTolOp && ep.max_rel < kTolOp && tok_inv);
        std::printf("    wide fp8 [%d x %d] ((1,32) and per-row scales), n in {1,3,8,11}: vs cpu %.1e, vs plain fp8 kernel %.1e "
                    "(tol %.0e); TB8 pass == per-token TB1 bitwise %s\n",
                    R, C, ec.max_rel, ep.max_rel, kTolOp, tok_inv ? "yes" : "NO");
        // ---- (c) int8, X not 16-byte aligned: the per-element i8 kernels (decode + tiled) -----
        const int Gp = 128;
        Pages cp(size_t(R) * C), qp(size_t(R) * (C / Gp) * 4), bp(size_t(R) * C * 2);
        for (Pages* pg : {&cp, &qp, &bp}) mtl->register_region(pg->p, pg->n);
        const std::vector<uint8_t> w = rand_bf16(G, size_t(R) * C, 0.02f);
        std::memcpy(bp.p, w.data(), w.size());
        ref::quantize_i8_rows(bp.p, R, C, Gp, reinterpret_cast<int8_t*>(cp.p), reinterpret_cast<float*>(qp.p));
        const ref::DenseW Wi{cp.p, ref::WDType::I8, R, C, reinterpret_cast<const float*>(qp.p), R, C / Gp, true};
        const float* Xu = X + 1;   // 4-byte offset: the wide kernel's float4 loads are off
        Err eu, ew;
        int bitwise = 0, cases = 0;
        for (int n : {1, 2, 9, 11}) {
            const std::vector<float> mu = run(*mtl, Wi, Xu, n);
            eu.merge(cmp(mu, run(*cpu, Wi, Xu, n)));
            std::vector<float> xa(Xu, Xu + size_t(n) * C);   // same values, 16-byte aligned (staged): wide kernel
            ew.merge(cmp(run(*mtl, Wi, xa.data(), n), mu));
            if (n > 1) {   // tiled i8 == per-token i8, bitwise
                ++cases;
                bool same = true;
                for (int t = 0; t < n; ++t) {
                    const std::vector<float> y1 = run(*mtl, Wi, Xu + size_t(t) * C, 1);
                    same &= std::equal(y1.begin(), y1.end(), mu.begin() + long(t) * R);
                }
                bitwise += same;
            }
        }
        CHECK(eu.max_rel < kTolOp && ew.max_rel < kTolOp && bitwise == cases);
        std::printf("    int8, unaligned X (per-element i8 kernels), n in {1,2,9,11}: vs cpu %.1e, vs wide i8 %.1e; tiled == per-token "
                    "bitwise %d/%d\n", eu.max_rel, ew.max_rel, bitwise, cases);
    }
}

// Dense-wide round: Backend::matmul_group (several projections of one X in one dispatch)
// must be bitwise the per-weight matmul() sequence on every route: the grouped kernel
// (<= 6 bound buffers), the per-weight fallback inside one op (> 6 buffers), staged
// (unregistered) operands, and the loop fallback (unaligned X, a non-wide weight, > 8).
static void test_dense_group() {
    auto cpu = make_cpu_backend();
    auto mtl = make_backend(BackendKind::Metal, metal_opts());
    Gauss G(4242);
    const int C = 3072, Gp = 128;
    // int8 "qmem": GDP-like q/k/v/beta/decay/z rows + a latent down, codes and scales in one chunk
    const std::vector<int> i8_rows = {384, 1152, 576, 72, 24, 192, 96};
    std::vector<size_t> i8_off;
    size_t qbytes = 0;
    for (int r : i8_rows) {
        i8_off.push_back(qbytes);
        qbytes += (size_t(r) * C + 255) / 256 * 256 + (size_t(r) * (C / Gp) * 4 + 255) / 256 * 256;
    }
    Pages qm(qbytes), f8m(size_t(2) << 20), r1(size_t(16) * C * 2), r2(size_t(16) * C * 2), xp(size_t(16) * C * 4 + 64);
    Pages yp(size_t(16) * 4096 * 4);
    for (Pages* pg : {&qm, &f8m, &r1, &r2, &xp, &yp}) mtl->register_region(pg->p, pg->n);
    std::vector<ref::DenseW> i8w;
    for (size_t i = 0; i < i8_rows.size(); ++i) {
        const int R = i8_rows[i];
        const std::vector<uint8_t> w = rand_bf16(G, size_t(R) * C, 0.02f);
        int8_t* codes = reinterpret_cast<int8_t*>(qm.p + i8_off[i]);
        float* sc = reinterpret_cast<float*>(qm.p + i8_off[i] + (size_t(R) * C + 255) / 256 * 256);
        ref::quantize_i8_rows(w.data(), R, C, Gp, codes, sc);
        i8w.push_back(ref::DenseW{reinterpret_cast<const uint8_t*>(codes), ref::WDType::I8, R, C, sc, R, C / Gp, true});
    }
    // fp8 "wmem": DSA-like q (rows 160) and k (rows 16), (1, 32) block scales
    std::vector<ref::DenseW> f8w;
    {
        size_t off = 0;
        for (int R : {160, 16}) {
            uint8_t* codes = f8m.p + off;
            off += (size_t(R) * C + 255) / 256 * 256;
            float* sc = reinterpret_cast<float*>(f8m.p + off);
            off += (size_t(R) * (C / 32) * 4 + 255) / 256 * 256;
            float blk[32];
            for (int r = 0; r < R; ++r)
                for (int b = 0; b < C / 32; ++b) {
                    for (float& x : blk) x = G() * 0.02f;
                    sc[size_t(r) * (C / 32) + size_t(b)] = ref::quantize_group(blk, 32, codes + size_t(r) * C + size_t(b) * 32);
                }
            f8w.push_back(ref::DenseW{codes, ref::WDType::F8E4M3, R, C, sc, R, C / 32, true});
        }
    }
    // bf16 routers (wide), each in its own region (the dense.bin live ranges)
    std::vector<ref::DenseW> bfw;
    for (Pages* pg : {&r1, &r2}) {
        const std::vector<uint8_t> w = rand_bf16(G, size_t(16) * C, 0.05f);
        std::memcpy(pg->p, w.data(), w.size());
        bfw.push_back(ref::DenseW{pg->p, ref::WDType::BF16, 16, C, nullptr, 0, 0, true});
    }
    float* X = reinterpret_cast<float*>(xp.p);
    const std::vector<float> xv = G.vec(size_t(16) * C);
    std::copy(xv.begin(), xv.end(), X);
    // One case: run the group into ys (registered unless `staged`), the per-weight matmul()s
    // into separate vectors; bitwise compare, and count the group's dispatches.
    int cases = 0, bitwise = 0;
    // ymode 0: outputs in one registered region; 1: staged vectors; 2: one registered region each
    std::vector<std::unique_ptr<Pages>> yregs;
    for (int i = 0; i < 8; ++i) {
        yregs.push_back(std::make_unique<Pages>(size_t(16) * 1152 * 4));
        mtl->register_region(yregs.back()->p, yregs.back()->n);
    }
    auto check = [&](const char* what, const std::vector<const ref::DenseW*>& ws, const float* x, int n, int ymode,
                     uint64_t want_disp) {
        const int k = int(ws.size());
        std::vector<std::vector<float>> ref_y(ws.size()), stg(ws.size());
        std::vector<float*> ys(ws.size());
        size_t off = 0;
        for (int i = 0; i < k; ++i) {
            ref_y[size_t(i)].assign(size_t(n) * size_t(ws[size_t(i)]->rows), -1.f);
            mtl->matmul(*ws[size_t(i)], x, n, ref_y[size_t(i)].data());
            if (ymode == 1) {
                stg[size_t(i)].assign(ref_y[size_t(i)].size(), -2.f);
                ys[size_t(i)] = stg[size_t(i)].data();
            } else if (ymode == 2) {
                ys[size_t(i)] = reinterpret_cast<float*>(yregs[size_t(i)]->p);
            } else {
                ys[size_t(i)] = reinterpret_cast<float*>(yp.p) + off;
                off += (size_t(n) * size_t(ws[size_t(i)]->rows) + 63) / 64 * 64;
            }
        }
        const Backend::BatchStats b0 = mtl->batch_stats();
        mtl->matmul_group(ws.data(), ys.data(), k, x, n);
        const uint64_t disp = mtl->batch_stats().dispatches - b0.dispatches;
        bool same = true;
        for (int i = 0; i < k; ++i)
            same &= std::memcmp(ys[size_t(i)], ref_y[size_t(i)].data(), ref_y[size_t(i)].size() * 4) == 0;
        ++cases;
        bitwise += same;
        CHECK(same && (want_disp == 0 || disp == want_disp));
        std::printf("    %-46s n=%-2d k=%d: %s, %llu dispatch(es)\n", what, n, k, same ? "BITWISE" : "DIFF",
                    static_cast<unsigned long long>(disp));
    };
    std::vector<const ref::DenseW*> gdp, moe, dsa, all;
    for (size_t i = 0; i < 6; ++i) gdp.push_back(&i8w[i]);
    moe = {&bfw[0], &bfw[1], &i8w[6]};
    dsa = {&f8w[0], &f8w[1], &i8w[3], &i8w[4]};
    for (int n : {1, 3, 8, 11}) {
        check("int8 x6 (one qmem chunk)", gdp, X, n, 0, 1);
        check("bf16 routers x2 + int8 down (4 buffers)", moe, X, n, 0, 1);
        check("fp8 x2 + int8 x2 (DSA-like)", dsa, X, n, 0, 1);
    }
    check("int8 x6, staged outputs", gdp, X, 1, 1, 1);
    {
        const std::vector<const ref::DenseW*> many = {&i8w[0], &f8w[0], &bfw[0], &bfw[1], &i8w[1], &f8w[1], &i8w[2]};
        check("mixed x7, 5 buffers: grouped", many, X, 2, 0, 1);
        // 4 weight buffers + 7 output regions > 6 slots: per-weight wide dispatches, one op
        check("mixed x7, 11 buffers: per-weight dispatches", many, X, 1, 2, 7);
        check("mixed x7, 11 buffers: per-weight dispatches", many, X, 9, 2, 7);
        // weights staged (vector copies): one stage buffer, still grouped
        std::vector<std::vector<uint8_t>> wc;
        std::vector<ref::DenseW> wcopy;
        for (const ref::DenseW* w : {&i8w[3], &i8w[4]}) {
            const size_t cb = size_t(w->rows) * C;
            std::vector<uint8_t> v(cb + size_t(w->rows) * (C / Gp) * 4 + 16);
            std::memcpy(v.data(), w->p, cb);
            wc.push_back(std::move(v));
        }
        for (size_t i = 0; i < wc.size(); ++i) {
            ref::DenseW w = i == 0 ? i8w[3] : i8w[4];
            w.p = wc[i].data();
            wcopy.push_back(w);
        }
        check("int8 x2, staged weights", {&wcopy[0], &wcopy[1]}, X, 1, 0, 1);
    }
    // loop fallbacks: X off by 4 bytes (int8 per-element kernels), a non-wide bf16, k > 8
    check("unaligned X (loop fallback)", gdp, X + 1, 3, 1, 6);
    ref::DenseW plain = bfw[0];
    plain.wide = false;
    check("non-wide bf16 member (loop fallback)", {&plain, &i8w[6]}, X, 1, 0, 2);
    std::vector<const ref::DenseW*> nine = gdp;
    nine.insert(nine.end(), {&i8w[6], &f8w[0], &f8w[1]});
    check("k = 9 (loop fallback)", nine, X, 1, 1, 9);
    // the CPU default (loop) is the per-weight result too
    {
        std::vector<std::vector<float>> a(3), b(3);
        std::vector<float*> ys;
        for (size_t i = 0; i < 3; ++i) {
            a[i].assign(size_t(2) * size_t(moe[i]->rows), 0.f);
            b[i].assign(a[i].size(), 1.f);
            cpu->matmul(*moe[i], X, 2, a[i].data());
            ys.push_back(b[i].data());
        }
        cpu->matmul_group(moe.data(), ys.data(), 3, X, 2);
        bool same = true;
        for (size_t i = 0; i < 3; ++i) same &= a[i] == b[i];
        CHECK(same);
        ++cases;
        bitwise += same;
    }
    std::printf("    matmul_group == per-weight matmul: %d/%d cases bitwise\n", bitwise, cases);
    CHECK(bitwise == cases);

    // ---- matmul_ep: the fused epilogue kernels == matmul + ffn_act / add / wide_write ops ----
    // (Backend::matmul_ep, the base-class sequence, run on the same Metal backend), every
    // output (Y, add_out, the 3 streams) bitwise; D = rows of W (the model's wide_write width).
    {
        const int S = 3, Rm = 1152;
        Pages stp(size_t(11) * S * Rm * 4), adp(size_t(11) * Rm * 4), aop(size_t(11) * Rm * 4);
        for (Pages* pg : {&stp, &adp, &aop}) mtl->register_region(pg->p, pg->n);
        const std::vector<float> wl = G.vec(size_t(S)), rl = G.vec(size_t(S)), addv = G.vec(size_t(11) * Rm, 0.3f);
        const std::vector<float> st0 = G.vec(size_t(11) * S * Rm);
        int ep_cases = 0, ep_bitwise = 0;
        for (const ref::DenseW* W : {&i8w[1], &f8w[0], &bfw[0]}) {
            for (int n : {1, 3, 8, 11}) {
                for (int mode = 0; mode < 4; ++mode) {   // act | ww | add + ww | act + add
                    MatmulEpilogue ep;
                    const size_t cnt = size_t(n) * size_t(W->rows);
                    ep.act = mode == 0 || mode == 3;
                    ep.act_clamp = 16.f;
                    std::vector<float> st_ref(st0.begin(), st0.begin() + long(size_t(n) * S * size_t(W->rows)));
                    std::vector<float> y_ref(cnt, -1.f), ao_ref(cnt, -1.f);
                    // reference: the op sequence (Backend::matmul_ep) on vectors (staged)
                    MatmulEpilogue er = ep;
                    if (mode >= 2) { er.add = addv.data(); er.add_out = ao_ref.data(); }
                    if (mode == 1 || mode == 2) {
                        er.ww_streams = st_ref.data(); er.ww_S = S; er.ww_write = wl.data(); er.ww_retention = rl.data();
                        er.ww_max_forget = 0.25f;
                    }
                    mtl->Backend::matmul_ep(*W, X, n, y_ref.data(), er);
                    // fused: registered outputs / streams / add input
                    float* y = reinterpret_cast<float*>(yp.p);
                    float* st = reinterpret_cast<float*>(stp.p);
                    float* ao = reinterpret_cast<float*>(aop.p);
                    float* ad = reinterpret_cast<float*>(adp.p);
                    std::copy(st0.begin(), st0.begin() + long(st_ref.size()), st);
                    std::copy(addv.begin(), addv.begin() + long(cnt), ad);
                    std::fill(y, y + cnt, -2.f);
                    std::fill(ao, ao + cnt, -2.f);
                    MatmulEpilogue ef = ep;
                    if (mode >= 2) { ef.add = ad; ef.add_out = ao; }
                    if (mode == 1 || mode == 2) {
                        ef.ww_streams = st; ef.ww_S = S; ef.ww_write = wl.data(); ef.ww_retention = rl.data();
                        ef.ww_max_forget = 0.25f;
                    }
                    const Backend::BatchStats b0 = mtl->batch_stats();
                    mtl->matmul_ep(*W, X, n, y, ef);
                    mtl->flush();
                    const uint64_t disp = mtl->batch_stats().dispatches - b0.dispatches;
                    bool same = std::memcmp(y, y_ref.data(), cnt * 4) == 0 && disp == 1;
                    if (mode >= 2) same &= std::memcmp(ao, ao_ref.data(), cnt * 4) == 0;
                    if (mode == 1 || mode == 2) same &= std::memcmp(st, st_ref.data(), st_ref.size() * 4) == 0;
                    ++ep_cases;
                    ep_bitwise += same;
                    if (!same)
                        std::printf("    matmul_ep DIFF: dt %d rows %d n %d mode %d (%llu dispatches)\n", int(W->dt), W->rows, n, mode,
                                    static_cast<unsigned long long>(disp));
                }
            }
        }
        // unaligned X: falls back to the op sequence itself (equal by construction, still checked vs the CPU)
        {
            MatmulEpilogue ep;
            ep.act = true;
            ep.act_clamp = 16.f;
            std::vector<float> ym(size_t(3) * size_t(i8w[0].rows)), yc(ym.size());
            mtl->matmul_ep(i8w[0], X + 1, 3, ym.data(), ep);
            cpu->matmul_ep(i8w[0], X + 1, 3, yc.data(), ep);
            const Err e = cmp(ym, yc);
            CHECK(e.max_rel < kTolOp);
        }
        std::printf("    matmul_ep (act | wide_write | add + wide_write | act + add) x {i8, fp8, bf16} x n {1,3,8,11}: "
                    "%d/%d cases bitwise the op sequence, 1 dispatch each\n", ep_bitwise, ep_cases);
        CHECK(ep_bitwise == ep_cases);
    }
}

// perf-verify-gate round: BackendOptions::wide_small_tb -- the wide dense kernels pass 2 tokens
// (n == 2) / 4 tokens (n == 3..4) instead of 8 (speculative verify forwards). Must be BITWISE the
// TB 8 path for every n (matmul, matmul_group grouped + per-weight fallback, matmul_ep), the
// model's prefill / decode / AutoSession transcripts identical, and n == 1 untouched. Plus a
// synthetic GPU timing of the verify-sized shapes (informational; no real weights).
static void test_wide_small_tb() {
    BackendOptions on = metal_opts(), off = metal_opts();
    on.wide_small_tb = true;
    auto mo = make_backend(BackendKind::Metal, off), mn = make_backend(BackendKind::Metal, on);
    Gauss G(5150);
    const int C = 3072, Gp = 128;
    // int8 [4099 x C] (rows not a multiple of NSG), fp8 (1, 32) blocks [1152 x C], wide bf16 [96 x C]
    const int Ri = 4099, Rf = 1152, Rb = 96;
    Pages ip(size_t(Ri) * C), isp(size_t(Ri) * (C / Gp) * 4), fp(size_t(Rf) * C), fsp(size_t(Rf) * (C / 32) * 4),
        bp(size_t(Rb) * C * 2), xp(size_t(16) * C * 4), yp(size_t(16) * Ri * 4);
    for (Backend* b : {mo.get(), mn.get()})
        for (Pages* pg : {&ip, &isp, &fp, &fsp, &bp, &xp, &yp}) b->register_region(pg->p, pg->n);
    {
        const std::vector<uint8_t> w = rand_bf16(G, size_t(Ri) * C, 0.02f);
        ref::quantize_i8_rows(w.data(), Ri, C, Gp, reinterpret_cast<int8_t*>(ip.p), reinterpret_cast<float*>(isp.p));
        float blk[32];
        float* fs = reinterpret_cast<float*>(fsp.p);
        for (int r = 0; r < Rf; ++r)
            for (int b = 0; b < C / 32; ++b) {
                for (float& x : blk) x = G() * 0.02f;
                fs[size_t(r) * (C / 32) + size_t(b)] = ref::quantize_group(blk, 32, fp.p + size_t(r) * C + size_t(b) * 32);
            }
        const std::vector<uint8_t> wb = rand_bf16(G, size_t(Rb) * C, 0.02f);
        std::memcpy(bp.p, wb.data(), wb.size());
    }
    float* X = reinterpret_cast<float*>(xp.p);
    {
        const std::vector<float> xv = G.vec(size_t(16) * C);
        std::copy(xv.begin(), xv.end(), X);
    }
    const ref::DenseW Wi{ip.p, ref::WDType::I8, Ri, C, reinterpret_cast<const float*>(isp.p), Ri, C / Gp, true};
    const ref::DenseW Wf{fp.p, ref::WDType::F8E4M3, Rf, C, reinterpret_cast<const float*>(fsp.p), Rf, C / 32, true};
    ref::DenseW Wb0{bp.p, ref::WDType::BF16, Rb, C, nullptr, 1, 1};
    Wb0.wide = true;
    const ref::DenseW Wb = Wb0;
    int cases = 0, bitwise = 0;
    auto run_mm = [&](Backend& b, const ref::DenseW& W, int n) {
        float* Y = reinterpret_cast<float*>(yp.p);
        std::fill(Y, Y + size_t(n) * size_t(W.rows), -3.f);
        b.matmul(W, X, n, Y);
        b.flush();
        return std::vector<float>(Y, Y + size_t(n) * size_t(W.rows));
    };
    // (a) matmul, registered operands (the model's in-place weights), n = 1..9
    for (const ref::DenseW* W : {&Wi, &Wf, &Wb})
        for (int n = 1; n <= 9; ++n) {
            const std::vector<float> a = run_mm(*mo, *W, n), b = run_mm(*mn, *W, n);
            ++cases;
            bitwise += a == b && same_bits(a.data(), b.data(), a.size() * 4);
        }
    // (b) matmul_group: the grouped kernel (3 weights, <= 6 slots) and staged outputs
    for (int n = 1; n <= 9; ++n) {
        const ref::DenseW* Ws[3] = {&Wi, &Wf, &Wb};
        std::vector<float> ya[3], yb[3];
        float* pa[3];
        float* pb[3];
        for (int i = 0; i < 3; ++i) {
            ya[i].assign(size_t(n) * size_t(Ws[i]->rows), -1.f);
            yb[i].assign(ya[i].size(), -2.f);
            pa[i] = ya[i].data();
            pb[i] = yb[i].data();
        }
        mo->matmul_group(Ws, pa, 3, X, n);
        mo->flush();
        mn->matmul_group(Ws, pb, 3, X, n);
        mn->flush();
        bool same = true;
        for (int i = 0; i < 3; ++i) same &= same_bits(ya[i].data(), yb[i].data(), ya[i].size() * 4);
        ++cases;
        bitwise += same;
    }
    // (c) matmul_ep: act + add (staged add / add_out), n = 1..9, every dtype
    for (const ref::DenseW* W : {&Wi, &Wf, &Wb})
        for (int n = 1; n <= 9; ++n) {
            const size_t cnt = size_t(n) * size_t(W->rows);
            const std::vector<float> addv = G.vec(cnt, 0.3f);
            std::vector<float> ya(cnt, -1.f), yb(cnt, -2.f), aoa(cnt, -1.f), aob(cnt, -2.f);
            MatmulEpilogue ea;
            ea.act = true;
            ea.act_clamp = 16.f;
            ea.add = addv.data();
            ea.add_out = aoa.data();
            MatmulEpilogue eb = ea;
            eb.add_out = aob.data();
            mo->matmul_ep(*W, X, n, ya.data(), ea);
            mo->flush();
            mn->matmul_ep(*W, X, n, yb.data(), eb);
            mn->flush();
            ++cases;
            bitwise += same_bits(ya.data(), yb.data(), cnt * 4) && same_bits(aoa.data(), aob.data(), cnt * 4);
        }
    CHECK(bitwise == cases);
    std::printf("    wide_small_tb on vs off: %d/%d cases bitwise (matmul i8 [%d x %d] / fp8 (1,32) / bf16 wide, matmul_group, "
                "matmul_ep act+add; n = 1..9)\n", bitwise, cases, Ri, C);
    // (d) model: int8 dense + wide kernels, chunk 3 prefill (n = 3 -> TB 4 tiles) and AutoSession
    //     greedy / sampled transcripts (verify forwards n = 2..7) identical with the option on / off.
    {
        const std::string dir = dir_of("model");
        WeightStore ws(dir);
        const ModelParams p = ModelParams::load(dir + "/params.json");
        auto q = [&](bool small, int chunk) {
            EngineConfig c = cfg_of(BackendKind::Metal, chunk);
            c.dense_quant = DenseQuant::Int8;
            c.dense_wide = true;
            c.backend_opts.mma_dense_min = 0;
            c.backend_opts.wide_small_tb = small;
            return c;
        };
        NemoModel m_off(ws, dir, p, q(false, 3)), m_on(ws, dir, p, q(true, 3)), m_on1(ws, dir, p, q(true, 1));
        const std::vector<int32_t> prompt = make_prompt(23, 99, p.vocab_size);
        const Trace a = run_trace(m_off, 0, prompt, 10), b = run_trace(m_on, 0, prompt, 10, &a.tokens),
                    c1 = run_trace(m_on1, 0, prompt, 10, &a.tokens);
        bool logits_same = a.logits.size() == b.logits.size() && a.logits.size() == c1.logits.size();
        for (size_t i = 0; logits_same && i < a.logits.size(); ++i)
            logits_same = same_bits(a.logits[i].data(), b.logits[i].data(), a.logits[i].size() * 4) &&
                          same_bits(b.logits[i].data(), c1.logits[i].data(), b.logits[i].size() * 4);
        CHECK(logits_same);
        bool auto_same = true;
        uint64_t drafted_steps = 0;
        for (const SamplerParams& sp : {SamplerParams{0.f, 1.f, 0.f}, SamplerParams{}}) {
            std::vector<int32_t> out[2];
            NemoModel* ms[2] = {&m_off, &m_on};
            for (int v = 0; v < 2; ++v) {
                AutoSession s(*ms[v], 0, sp, 17, 19, 6, 3, 1, 8, 0.01f, 0.0f, 0.0f);
                Sampler first(sp, 3), plain(sp, 4);
                out[v] = s.start(prompt, first);
                while (out[v].size() < prompt.size() + 24) s.step(out[v], plain);
                if (v == 1) drafted_steps += s.auto_stats().mtp_drafted_steps + s.auto_stats().lookup_drafted_steps;
            }
            auto_same &= out[0] == out[1];
        }
        CHECK(auto_same && drafted_steps > 0);
        std::printf("    model (int8 wide, mma off): chunk-3 prefill + decode logits off == on == on/chunk 1 bitwise %s; "
                    "AutoSession greedy + sampled transcripts identical %s (%llu drafted steps)\n",
                    logits_same ? "yes" : "NO", auto_same ? "yes" : "NO", static_cast<unsigned long long>(drafted_steps));
    }
    // (e) synthetic GPU timing, verify-sized n: one command buffer of 64 matmuls per point,
    //     best of 5 (informational: the decision needs the real-weight verify fwd A/B).
    {
        const int Rl = 32768;   // lm-head-like stripe
        Pages lp(size_t(Rl) * C), lsp(size_t(Rl) * (C / Gp) * 4), ly(size_t(8) * Rl * 4);
        for (Backend* b : {mo.get(), mn.get()})
            for (Pages* pg : {&lp, &lsp, &ly}) b->register_region(pg->p, pg->n);
        {
            int8_t* codes = reinterpret_cast<int8_t*>(lp.p);
            float* sc = reinterpret_cast<float*>(lsp.p);
            for (size_t i = 0; i < size_t(Rl) * C; ++i) codes[i] = int8_t(int((uint32_t(i) * 2654435761u) >> 25) - 64);
            for (size_t i = 0; i < size_t(Rl) * (C / Gp); ++i) sc[i] = 1e-3f;
        }
        const ref::DenseW Wl{lp.p, ref::WDType::I8, Rl, C, reinterpret_cast<const float*>(lsp.p), Rl, C / Gp, true};
        auto time_us = [&](Backend& b, const ref::DenseW& W, int n, float* Y) {
            double best = 1e30;
            for (int rep = 0; rep < 5; ++rep) {
                b.set_deferred(true);
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 64; ++i) b.matmul(W, X, n, Y);
                b.wait(b.submit());
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 64.0;
                b.set_deferred(false);
                best = std::min(best, us);
            }
            return best;
        };
        struct Shape { const char* name; const ref::DenseW* W; float* Y; };
        const Shape shapes[] = {{"i8 4099x3072", &Wi, reinterpret_cast<float*>(yp.p)},
                                {"fp8 1152x3072", &Wf, reinterpret_cast<float*>(yp.p)},
                                {"i8 32768x3072", &Wl, reinterpret_cast<float*>(ly.p)}};
        for (const Shape& sh : shapes) {
            std::printf("    timing %-14s us/call (TB8 -> small TB):", sh.name);
            for (int n = 1; n <= 4; ++n) {
                time_us(*mo, *sh.W, n, sh.Y);   // warm
                const double t8 = time_us(*mo, *sh.W, n, sh.Y), ts = time_us(*mn, *sh.W, n, sh.Y);
                std::printf("  n%d %.1f -> %.1f (%+.0f%%)", n, t8, ts, 100.0 * (ts - t8) / t8);
            }
            std::printf("\n");
        }
    }
}

static void test_dense_model() {
    const std::string dir = dir_of("model");
    WeightStore ws(dir);
    const ModelParams p = ModelParams::load(dir + "/params.json");
    const int V = p.vocab_size, STEPS = 12;
    const std::vector<int32_t> prompt = make_prompt(40, 77, V);
    auto q = [](EngineConfig c) {
        c.dense_quant = DenseQuant::Int8;
        c.dense_wide = true;
        return c;
    };
    NemoModel cpu_x(ws, dir, p, cfg_of(BackendKind::Cpu, 64)), mtl_x(ws, dir, p, cfg_of(BackendKind::Metal, 64));
    NemoModel cpu_q(ws, dir, p, q(cfg_of(BackendKind::Cpu, 64))), mtl_q(ws, dir, p, q(cfg_of(BackendKind::Metal, 64)));
    NemoModel mtl_q1(ws, dir, p, q(cfg_of(BackendKind::Metal, 1)));
    // (a) what was quantized: every BF16 projection (the synthetic model ships no FP8), one
    //     registered chunk, the BF16 originals out of the GPU-visible set (live ranges only)
    const DenseQuantInfo& di = mtl_q.dense_quant_info();
    int bf16_proj = 0, i8_proj = 0;
    for (const auto& kv : ws.tensors()) {
        const std::string& n = kv.first;
        if (kv.second.role != "dense" || kv.second.dt != "BF16" || kv.second.shape.size() != 2) continue;
        (void)n;
        ++bf16_proj;
    }
    i8_proj = di.tensors;
    CHECK(di.tensors > 0 && di.i8_bytes < di.bf16_bytes && di.gpu_ranges >= 0 && cpu_q.dense_quant_info().tensors == di.tensors);
    CHECK(mtl_q.unconsumed_tensors().empty() && mtl_x.dense_quant_info().tensors == 0 && mtl_x.dense_quant_info().gpu_ranges == -1);
    // default skip list "router": the gates stay BF16 (GPU-visible ranges); "none" quantizes them too
    EngineConfig cn = q(cfg_of(BackendKind::Cpu, 64));
    cn.dense_quant_skip = "none";
    NemoModel cpu_n(ws, dir, p, cn);
    const int n_router = p.n_experts > 0 ? int(cpu_n.dense_quant_info().tensors - di.tensors) : 0;
    CHECK(n_router > 0 && di.gpu_ranges > 0);
    std::printf("    int8 at load: %d projections (%.2f MB bf16 -> %.2f MB codes + scales; %d 2-D BF16 tensors in the file), "
                "router gates kept bf16 (%d more with skip none), GPU-visible dense.bin %d ranges / %.2f MB\n",
                i8_proj, double(di.bf16_bytes) / 1e6, double(di.i8_bytes) / 1e6, bf16_proj, n_router, di.gpu_ranges,
                double(di.gpu_bytes) / 1e6);
    // (b) the int8 model is the same function on both backends (teacher-forced), greedy too
    const Trace tc = run_trace(cpu_q, 0, prompt, STEPS);
    const Trace tm = run_trace(mtl_q, 0, prompt, STEPS, &tc.tokens);
    Err e_be;
    for (size_t i = 0; i < tc.logits.size(); ++i) e_be.merge(cmp(tm.logits[i], tc.logits[i]));
    const Trace fc = run_trace(cpu_q, 1, prompt, STEPS), fm = run_trace(mtl_q, 1, prompt, STEPS);
    // Control: exact weights through the same wide kernels, metal vs cpu. Every projection now
    // reassociates (4- / 16-wide partial dots), and the synthetic trunk turns that into
    // bf16-rounding quanta of the wide-residual reads (see metal_dims): the elementwise error
    // can exceed the 1e-3 witness of the plain kernels, so this uses the FP8 test's flip
    // envelope; rel-L2 stays ~1e-4.
    EngineConfig cw = cfg_of(BackendKind::Metal, 64);
    cw.dense_wide = true;
    NemoModel mtl_w(ws, dir, p, cw);
    const Trace tcx = run_trace(cpu_x, 0, prompt, STEPS);
    const Trace twx = run_trace(mtl_w, 0, prompt, STEPS, &tcx.tokens);
    Err e_ctl;
    for (size_t i = 0; i < tcx.logits.size(); ++i) e_ctl.merge(cmp(twx.logits[i], tcx.logits[i]));
    CHECK(e_be.max_rel < kFlipElem && e_be.l2 < kFlipL2 && fc.tokens == fm.tokens);
    std::printf("    int8 dense, metal vs cpu (teacher-forced): rel err %.2e rel-L2 %.2e (envelope %.2f / %.0e); control, exact weights\n"
                "    + wide kernels: %.2e / %.2e; free-running greedy %s\n",
                e_be.max_rel, e_be.l2, kFlipElem, kFlipL2, e_ctl.max_rel, e_ctl.l2, fc.tokens == fm.tokens ? "identical" : "DIFFERS");
    // (c) token-tiled semantics: chunk 1 (every matmul n = 1, TB1) == chunk 64 (TB8), bitwise.
    //     The 40-token chunk would take the tensor-unit route (n >= 16, not bitwise TB; its own
    //     chunk invariance: test_dense_mma), so the chunk-64 side here pins the TB kernels.
    EngineConfig ctb = q(cfg_of(BackendKind::Metal, 64));
    ctb.backend_opts.mma_dense_min = 0;
    NemoModel mtl_qtb(ws, dir, p, ctb);
    const Trace t64 = run_trace(mtl_qtb, 0, prompt, STEPS, &tc.tokens);
    const Trace t1 = run_trace(mtl_q1, 0, prompt, STEPS, &tc.tokens);
    bool chunk_bitwise = true;
    for (size_t i = 0; i < t64.logits.size(); ++i) chunk_bitwise &= t1.logits[i] == t64.logits[i];
    CHECK(chunk_bitwise);
    std::printf("    int8 dense on metal (TB kernels): prefill chunk 1 == chunk 64 logits bitwise %s\n", chunk_bitwise ? "yes" : "NO");
    // (d) int8 vs exact on Metal, teacher-forced on the exact transcript; flips only at near-ties
    const Trace tx = run_trace(mtl_x, 0, prompt, STEPS);
    const Trace tq = run_trace(mtl_q, 0, prompt, STEPS, &tx.tokens);
    Err e_q;
    int agree = 0, explained = 0;
    for (size_t i = 0; i < tx.logits.size(); ++i) {
        const Err e = cmp(tq.logits[i], tx.logits[i]);
        e_q.merge(e);
        const bool same = argmax(tq.logits[i].data(), V) == argmax(tx.logits[i].data(), V);
        agree += same;
        if (!same) explained += top2_margin(tx.logits[i].data(), V) <= 2 * e.max_abs;
    }
    CHECK(e_q.l2 < 5e-2 && explained == int(tx.logits.size()) - agree);
    std::printf("    int8 vs exact dense (metal, teacher-forced, %zu positions): logits rel-L2 %.2e, max abs %.2e of |logit| <= %.2f; "
                "argmax agrees %d/%zu\n", tx.logits.size(), e_q.l2, e_q.max_abs, e_q.ref_max, agree, tx.logits.size());
    // (e) the wide kernels alone (no quantization) keep metal greedy == cpu
    const Trace fw = run_trace(mtl_w, 1, prompt, STEPS), fx = run_trace(cpu_x, 1, prompt, STEPS);
    CHECK(fw.tokens == fx.tokens && mtl_w.dense_quant_info().wide_tensors > 0);
    std::printf("    exact weights + wide dense kernels: metal greedy transcript %s cpu (%d tokens)\n", fw.tokens == fx.tokens ? "==" : "!=", STEPS);
    // (f) class skip list + the per-class check (BF16 originals kept GPU-visible; observe())
    EngineConfig ck = q(cfg_of(BackendKind::Metal, 64));
    ck.dense_quant_skip = "router, latent";
    ck.dense_check = true;
    NemoModel mtl_c(ws, dir, p, ck);
    run_trace(mtl_c, 0, prompt, 4, &tc.tokens);
    const DenseCheck* dc = mtl_c.dense_check();
    CHECK(dc && mtl_c.dense_quant_info().gpu_ranges == -1);
    bool skipped = dc && dc->cls[size_t(DenseClass::Router)].tensors == 0 && dc->cls[size_t(DenseClass::Latent)].tensors == 0;
    bool seen = dc != nullptr;
    double worst = 0;
    std::string line;
    if (dc)
        for (int k = 0; k < int(DenseClass::kN); ++k) {
            const DenseClassStats& c = dc->cls[k];
            if (!c.tensors) continue;
            seen &= c.w_rel_l2() > 0 && c.w_rel_l2() < 2e-2 && (c.calls == 0 || (c.rows > 0 && c.mean_rel() > 0));
            worst = std::max(worst, c.mean_rel());   // (max: per-row rel-L2 of 2-wide gdp_gate rows is noisy near 0)
            char b[128];
            std::snprintf(b, sizeof b, " %s w %.1e y %.1e/%.1e (%llu)", dense_class_name(DenseClass(k)), c.w_rel_l2(), c.mean_rel(),
                          c.max_rel, (unsigned long long)c.calls);
            line += b;
        }
    seen &= dc && dc->cls[size_t(DenseClass::GdpQkv)].calls > 0 && dc->cls[size_t(DenseClass::Shared)].calls > 0;   // (mtp_linear: MTP not run)
    CHECK(skipped && seen && worst < 2e-2);
    bool threw = false;
    try {
        EngineConfig bad = q(cfg_of(BackendKind::Cpu, 64));
        bad.dense_quant_skip = "routers";
        NemoModel m(ws, dir, p, bad);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    std::printf("    dense check (skip router,latent: kept bf16 %s; unknown class rejected %s):%s\n", skipped ? "yes" : "NO",
                threw ? "yes" : "NO", line.c_str());
}

// =====================================================================================
// 4d. prefill-mma round (REPORT-prefill-mma.md): int8 / wide-FP8 / wide-BF16 projections of n >= 16 tokens
//     on the tensor units (kernels/backend/mma_kernels.metal)
// =====================================================================================
static void test_dense_mma() {
    // Registered pages must outlive the backends (a region's no-copy buffer keeps the mapping it
    // was made from; a later mmap at an overlapping address would resolve to the stale buffer):
    // `keep` is declared first, so it is destroyed last.
    std::vector<std::unique_ptr<Pages>> keep;
    auto pages = [&keep](size_t bytes) -> Pages& {
        keep.push_back(std::make_unique<Pages>(bytes));
        return *keep.back();
    };
    BackendOptions off = metal_opts(), xso = metal_opts();
    off.mma_dense_min = 0;
    xso.mma_dense_xs = true;
    auto mma = make_backend(BackendKind::Metal, metal_opts()), tb = make_backend(BackendKind::Metal, off),
         mxs = make_backend(BackendKind::Metal, xso);
    if (mma->mma_dense_min() == 0) {   // no Metal 4 / MetalPerformancePrimitives: the route is off
        std::printf("    SKIP: tensor-unit route unavailable on this device / OS (kernels never routed to)\n");
        return;
    }
    CHECK(mma->mma_dense_min() == 16 && tb->mma_dense_min() == 0);
    const auto bes = {mma.get(), tb.get(), mxs.get()};
    Gauss G(4242);
    auto run = [](Backend& be, const ref::DenseW& W, const float* X, int n) {
        std::vector<float> Y(size_t(n) * size_t(W.rows), 7.f);
        be.matmul(W, X, n, Y.data());
        return Y;
    };
    // The kernel's math, in double: X and W rounded exactly as the kernel rounds them
    // (x -> fp16, or exact for the hi + lo kernels; int8: fp16(code * scale); fp8: e4m3 * scale,
    // exact in bf16; bf16: exact), exact products.
    auto ref_mm = [](const ref::DenseW& W, const float* X, int n, bool x_exact) {
        const int R = W.rows, C = W.cols, bm = R / W.s_rows, bn = C / W.s_cols;
        std::vector<double> wq(size_t(R) * size_t(C));
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) {
                const size_t i = size_t(r) * size_t(C) + size_t(c);
                if (W.dt == ref::WDType::BF16) {
                    uint16_t h;
                    std::memcpy(&h, W.p + 2 * i, 2);
                    wq[i] = double(ref::bf16_to_f32(h));
                    continue;
                }
                const float s = W.scale[size_t(r / bm) * size_t(W.s_cols) + size_t(c / bn)];
                wq[i] = W.dt == ref::WDType::I8 ? double(_Float16(float(int8_t(W.p[i])) * s))
                                                : double(ref::fp8_e4m3_decode(W.p[i])) * double(s);
            }
        std::vector<double> xq(size_t(n) * size_t(C));
        for (size_t i = 0; i < xq.size(); ++i) xq[i] = x_exact ? double(X[i]) : double(_Float16(X[i]));
        std::vector<float> Y(size_t(n) * size_t(R));
        for (int t = 0; t < n; ++t)
            for (int r = 0; r < R; ++r) {
                double a = 0;
                for (int c = 0; c < C; ++c) a += xq[size_t(t) * C + size_t(c)] * wq[size_t(r) * C + size_t(c)];
                Y[size_t(t) * R + size_t(r)] = float(a);
            }
        return Y;
    };
    struct Case { int R, C; };
    // row tails (4, 72, 100, 136), split K (1 to 8 planes: rows / 64 tiles < 128), K = 96 / 256 / 768 / 3072
    const std::vector<Case> cases = {{4, 256}, {72, 3072}, {100, 768}, {136, 96}, {1536, 3072}, {8320, 256}};
    // fp16-x kernels; hi + lo x with exact W (fp8 with mma_dense_xs, bf16); hi + lo x, int8 W
    Err e_ref, e_tb, x_ref, x_tb, i_ref, i_tb;
    int det = 0, indep = 0, ncase = 0;
    for (const Case& cs : cases) {
        const int R = cs.R, C = cs.C;
        Pages &wp = pages(size_t(R) * C), &qp = pages(size_t(R) * size_t(C / 32) * 4), &xp = pages(size_t(129) * C * 4),
              &bp = pages(size_t(R) * C * 2);
        for (Pages* pg : {&wp, &qp, &xp, &bp})
            for (Backend* b : bes) b->register_region(pg->p, pg->n);
        float* X = reinterpret_cast<float*>(xp.p);
        const std::vector<float> xv = G.vec(size_t(129) * C);
        std::copy(xv.begin(), xv.end(), X);
        float* sc = reinterpret_cast<float*>(qp.p);
        // int8, per-(row, gcd(128, C)) scales (the dense-quant layout)
        const int Gp = std::gcd(128, C);
        const std::vector<uint8_t> w = rand_bf16(G, size_t(R) * C, 0.02f);
        std::memcpy(bp.p, w.data(), w.size());
        ref::quantize_i8_rows(bp.p, R, C, Gp, reinterpret_cast<int8_t*>(wp.p), sc);
        const ref::DenseW Wi{wp.p, ref::WDType::I8, R, C, sc, R, C / Gp, true};
        // fp8 (1, 32) blocks / per-row / one per-tensor scale, codes from the same random weights
        Pages &fp = pages(size_t(R) * C), &fs = pages(size_t(R) * size_t(C / 32) * 4);
        for (Pages* pg : {&fp, &fs})
            for (Backend* b : bes) b->register_region(pg->p, pg->n);
        float* fsc = reinterpret_cast<float*>(fs.p);
        for (int r = 0; r < R; ++r)
            for (int b = 0; b < C / 32; ++b) {
                float blk[32];
                for (float& x : blk) x = G() * 0.02f;
                fsc[size_t(r) * (C / 32) + size_t(b)] = ref::quantize_group(blk, 32, fp.p + size_t(r) * C + size_t(b) * 32);
            }
        std::vector<float> srow(size_t(R), 0.f), sten{std::ldexp(1.f, -9)};
        for (int r = 0; r < R; ++r) srow[size_t(r)] = std::ldexp(1.f, -10 + r % 6);
        const std::vector<ref::DenseW> Ws = {Wi, {fp.p, ref::WDType::F8E4M3, R, C, fsc, R, C / 32, true},
                                             {fp.p, ref::WDType::F8E4M3, R, C, srow.data(), R, 1, true},
                                             {fp.p, ref::WDType::F8E4M3, R, C, sten.data(), 1, 1, true},
                                             {bp.p, ref::WDType::BF16, R, C, nullptr, 1, 1, true}};
        for (const ref::DenseW& W : Ws)
            for (int n : {16, 37, 64, 129}) {
                if (R * C > 3000000 && n != 64) continue;   // big shapes: one n (the reference is O(n R C))
                const bool bf = W.dt == ref::WDType::BF16;
                const std::vector<float> ym = run(*mma, W, X, n), yt = run(*tb, W, X, n), yr = ref_mm(W, X, n, true);
                ++ncase;
                if (bf) {   // always hi + lo
                    x_ref.merge(cmp(ym, yr));
                    x_tb.merge(cmp(ym, yt));
                } else {
                    e_ref.merge(cmp(ym, ref_mm(W, X, n, false)));
                    e_tb.merge(cmp(ym, yt));
                    const std::vector<float> yx = run(*mxs, W, X, n);
                    (W.dt == ref::WDType::I8 ? i_ref : x_ref).merge(cmp(yx, yr));
                    (W.dt == ref::WDType::I8 ? i_tb : x_tb).merge(cmp(yx, yt));
                }
                det += ym == run(*mma, W, X, n);
                // a token's output does not depend on the other tokens of the call: rows 0..n-9 of
                // an (n - 8)-token call == the first rows here; tokens 8.. of a call starting at X + 8
                const std::vector<float> ya = run(*mma, W, X, n - 8 >= 16 ? n - 8 : 16);
                const std::vector<float> yb = run(*mma, W, X + size_t(8) * C, n - 8 >= 16 ? n - 8 : 16);
                const size_t k = size_t(std::min(n - 8, 16)) * size_t(R);
                indep += std::equal(ya.begin(), ya.begin() + long(k), ym.begin()) &&
                         std::equal(yb.begin(), yb.begin() + long(k), ym.begin() + long(size_t(8) * R));
            }
    }
    // vs the double reference: f32 accumulation only (no tolerance for any coarser arithmetic);
    // vs the f32 TB kernels: the fp16 rounding of x (and of int8 * scale) -- ~3e-4 rel-L2.
    // hi + lo x: vs the exact-x reference the same f32 budget; vs TB: exact W (fp8, bf16) f32-class
    // (two f32 summation orders), int8 keeps the fp16 rounding of code * scale.
    CHECK(e_ref.max_rel < 1e-4 && e_ref.l2 < 1e-5 && e_tb.l2 < 1e-3 && det == ncase && indep == ncase);
    CHECK(x_ref.max_rel < 1e-4 && x_ref.l2 < 1e-5 && x_tb.l2 < 1e-5 && i_ref.max_rel < 1e-4 && i_ref.l2 < 1e-5 &&
          i_tb.l2 < 1e-3);
    std::printf("    mma [rows 4..8320 x cols 96..3072, tails, split K 1..8] int8 + fp8 (3 scale layouts) + bf16, n in "
                "{16,37,64,129}: %d cases\n      fp16 x (int8, fp8): vs exact-rounding f64 reference: max rel %.1e rel-L2 %.1e "
                "(f32 accumulation); vs f32 TB kernels: max rel %.1e rel-L2 %.1e\n      hi + lo x, exact W (fp8 --mma-xs, "
                "bf16): vs f64 reference max rel %.1e rel-L2 %.1e; vs TB max rel %.1e rel-L2 %.1e\n      hi + lo x, int8 "
                "(--mma-xs): vs f64 reference max rel %.1e rel-L2 %.1e; vs TB max rel %.1e rel-L2 %.1e\n      repeat bitwise "
                "%d/%d; token independent of call composition %d/%d\n",
                ncase, e_ref.max_rel, e_ref.l2, e_tb.max_rel, e_tb.l2, x_ref.max_rel, x_ref.l2, x_tb.max_rel,
                x_tb.l2, i_ref.max_rel, i_ref.l2, i_tb.max_rel, i_tb.l2, det, ncase, indep, ncase);

    // routing: n < 16, an unaligned X, non-wide BF16 / FP8 never take the route (bitwise the TB path)
    {
        const int R = 136, C = 256;
        Pages &wp = pages(size_t(R) * C), &qp = pages(size_t(R) * 8 * 4), &xp = pages(size_t(65) * C * 4);
        for (Pages* pg : {&wp, &qp, &xp})
            for (Backend* b : bes) b->register_region(pg->p, pg->n);
        for (size_t i = 0; i < size_t(R) * C; ++i) wp.p[i] = uint8_t(G() > 0 ? 0x30 : 0xb4);
        float* sc = reinterpret_cast<float*>(qp.p);
        for (int i = 0; i < R * 8; ++i) sc[i] = 0.01f;
        float* X = reinterpret_cast<float*>(xp.p);
        const std::vector<float> xv = G.vec(size_t(65) * C);
        std::copy(xv.begin(), xv.end(), X);
        const ref::DenseW Wi{wp.p, ref::WDType::I8, R, C, sc, R, 2, true};
        const ref::DenseW Wf{wp.p, ref::WDType::F8E4M3, R, C, sc, R, 8, false};   // not wide
        const ref::DenseW Wb{wp.p, ref::WDType::BF16, R, C / 2, nullptr, 1, 1, false};   // not wide
        const ref::DenseW Wbw{wp.p, ref::WDType::BF16, R, C / 2, nullptr, 1, 1, true};
        bool same = run(*mma, Wi, X, 15) == run(*tb, Wi, X, 15) && run(*mma, Wi, X + 1, 40) == run(*tb, Wi, X + 1, 40) &&
                    run(*mma, Wf, X, 40) == run(*tb, Wf, X, 40) && run(*mma, Wb, X, 40) == run(*tb, Wb, X, 40) &&
                    run(*mma, Wbw, X, 15) == run(*tb, Wbw, X, 15);
        const bool taken = run(*mma, Wi, X, 16) != run(*tb, Wi, X, 16) && run(*mma, Wbw, X, 16) != run(*tb, Wbw, X, 16) &&
                           run(*mxs, Wi, X, 16) != run(*mma, Wi, X, 16) && run(*mxs, Wbw, X, 16) == run(*mma, Wbw, X, 16);
        CHECK(same && taken);
        std::printf("    routing: n = 15 / unaligned X / non-wide fp8, bf16 stay on the TB kernels bitwise %s; n = 16 int8, wide "
                    "bf16 take the route, --mma-xs switches int8 only %s\n", same ? "yes" : "NO", taken ? "yes" : "NO");
    }
    // model: int8 + wide dense (the real config) -- MMA chunk 16 == 32 == 96 bitwise (every chunk
    // >= 16 tokens, prompt 96); vs the TB kernels (mma off) teacher-forced: within the flip envelope
    {
        const std::string dir = dir_of("model");
        WeightStore ws(dir);
        const ModelParams p = ModelParams::load(dir + "/params.json");
        const int V = p.vocab_size, STEPS = 8;
        const std::vector<int32_t> prompt = make_prompt(96, 515, V);
        auto q = [](EngineConfig c, int mma_min, bool xs = false) {
            c.dense_quant = DenseQuant::Int8;
            c.dense_wide = true;
            c.backend_opts.mma_dense_min = mma_min;
            c.backend_opts.mma_dense_xs = xs;
            return c;
        };
        NemoModel m16(ws, dir, p, q(cfg_of(BackendKind::Metal, 16), 16)), m32(ws, dir, p, q(cfg_of(BackendKind::Metal, 32), 16));
        NemoModel m96(ws, dir, p, q(cfg_of(BackendKind::Metal, 96), 16)), mtb(ws, dir, p, q(cfg_of(BackendKind::Metal, 64), 0));
        NemoModel mx(ws, dir, p, q(cfg_of(BackendKind::Metal, 64), 16, true));
        const Trace t_tb = run_trace(mtb, 0, prompt, STEPS);
        const Trace t16 = run_trace(m16, 0, prompt, STEPS, &t_tb.tokens), t32 = run_trace(m32, 0, prompt, STEPS, &t_tb.tokens),
                    t96 = run_trace(m96, 0, prompt, STEPS, &t_tb.tokens), tx = run_trace(mx, 0, prompt, STEPS, &t_tb.tokens);
        const bool chunk_inv = t16.logits == t32.logits && t16.logits == t96.logits;
        Err e, ex;
        int agree = 0, agree_x = 0;
        for (size_t i = 0; i < t_tb.logits.size(); ++i) {
            e.merge(cmp(t96.logits[i], t_tb.logits[i]));
            ex.merge(cmp(tx.logits[i], t_tb.logits[i]));
            agree += argmax(t96.logits[i].data(), V) == argmax(t_tb.logits[i].data(), V);
            agree_x += argmax(tx.logits[i].data(), V) == argmax(t_tb.logits[i].data(), V);
        }
        CHECK(chunk_inv && e.max_rel < kFlipElem && e.l2 < kFlipL2 && ex.max_rel < kFlipElem && ex.l2 < kFlipL2);
        std::printf("    model (int8 + wide, 96-tok prompt + %d decode): mma chunk 16 == 32 == 96 logits bitwise %s; vs TB kernels "
                    "(teacher-forced): max rel %.2e rel-L2 %.2e (envelope %.2f / %.0e), argmax %d/%zu;\n      with --mma-xs: "
                    "max rel %.2e rel-L2 %.2e, argmax %d/%zu\n",
                    STEPS, chunk_inv ? "yes" : "NO", e.max_rel, e.l2, kFlipElem, kFlipL2, agree, t_tb.logits.size(), ex.max_rel,
                    ex.l2, agree_x, t_tb.logits.size());
    }
}

// =====================================================================================
// 4e. prefix checkpoints (REPORT-perf-prefix-ckpt.md): GPU copies of a slot's GDP state into its
//     checkpoint slots; restore + tail == fresh prefill on the chunk-invariant routes
// =====================================================================================
// KV + indexer rows [0, len), the GDP slot and last hidden of (a, sa) vs (b, sb), bitwise.
static bool state_equal(const NemoModel& a, int sa, const NemoModel& b, int sb, int64_t len) {
    if (a.pos(sa) != len || b.pos(sb) != len) return false;
    for (int l = 0; l < a.kv().n_layers(); ++l) {
        const KVView x = a.kv().view(l, sa, {0, len}), y = b.kv().view(l, sb, {0, len});
        if (!same_bits(x.k, y.k, size_t(len) * x.row_bytes) || !same_bits(x.v, y.v, size_t(len) * x.row_bytes)) return false;
    }
    for (int l = 0; l < a.indexer().n_layers(); ++l) {
        const IndexerView x = a.indexer().view(l, sa, {0, len}), y = b.indexer().view(l, sb, {0, len});
        if (!same_bits(x.key, y.key, size_t(len) * x.key_row_bytes) || !same_bits(x.scale, y.scale, size_t(len) * 4)) return false;
    }
    for (int l = 0; l < a.gdp_state().n_layers(); ++l)
        if (!same_bits(a.gdp_state().block(sa, l), b.gdp_state().block(sb, l), a.gdp_state().shape().layer_bytes())) return false;
    const std::vector<float>&ha = a.last_hidden(sa), &hb = b.last_hidden(sb);
    return ha.size() == hb.size() && same_bits(ha.data(), hb.data(), ha.size() * 4);
}

// Speculative-verify round (REPORT-spec-verify.md): the same tensor-unit kernels with 16-token x
// 128-row tiles for mma_dense_small <= n < mma_dense_min (verify-sized calls).
//   numerics:     vs f64 with exact x (X is always hi + lo): f32 accumulation; vs the TB kernels
//   independence: repeat; a token's row does not depend on the other tokens of the call or on n
//   routing:      n below / above the range and unaligned X are bitwise the other routes;
//                 matmul_group / matmul_ep take the route per weight; dense_min 0 caps it at 16
//   model:        verify forwards of 7 tokens (dense + experts from 5) vs the SIMD kernels, then a
//                 rollback; lookup sessions draft, repeat bitwise
static void test_dense_mma_small() {
    std::vector<std::unique_ptr<Pages>> keep;   // outlives the backends (test_dense_mma)
    auto pages = [&keep](size_t bytes) -> Pages& {
        keep.push_back(std::make_unique<Pages>(bytes));
        return *keep.back();
    };
    BackendOptions so = metal_opts(), no = metal_opts(), oo = metal_opts(), off = metal_opts();
    so.mma_dense_small = 5;
    oo.mma_dense_small = 5;
    oo.mma_dense_min = 0;
    off.mma_dense_min = 0;
    auto sm = make_backend(BackendKind::Metal, so), base = make_backend(BackendKind::Metal, no),
         only = make_backend(BackendKind::Metal, oo), tb = make_backend(BackendKind::Metal, off);
    CHECK(base->mma_dense_small() == 0 && tb->mma_dense_small() == 0);   // the default: off
    if (sm->mma_dense_small() == 0) {
        std::printf("    SKIP: tensor-unit route unavailable on this device / OS (kernels never routed to)\n");
        return;
    }
    CHECK(sm->mma_dense_small() == 5 && only->mma_dense_small() == 5 && only->mma_dense_min() == 0);
    const auto bes = {sm.get(), base.get(), only.get(), tb.get()};
    auto reg = [&](Pages& pg) -> Pages& {
        for (Backend* b : bes) b->register_region(pg.p, pg.n);
        return pg;
    };
    Gauss G(777);
    auto run = [](Backend& be, const ref::DenseW& W, const float* X, int n) {
        std::vector<float> Y(size_t(n) * size_t(W.rows), 7.f);
        be.matmul(W, X, n, Y.data());
        return Y;
    };
    // W rounded as the kernel rounds it (int8: fp16(code * scale); fp8, bf16: exact), exact X, f64
    auto ref_mm = [](const ref::DenseW& W, const float* X, int n) {
        const int R = W.rows, C = W.cols, bm = R / W.s_rows, bn = C / W.s_cols;
        std::vector<float> Y(size_t(n) * size_t(R));
        std::vector<double> w(static_cast<size_t>(C));
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                const size_t i = size_t(r) * size_t(C) + size_t(c);
                if (W.dt == ref::WDType::BF16) {
                    uint16_t h;
                    std::memcpy(&h, W.p + 2 * i, 2);
                    w[size_t(c)] = double(ref::bf16_to_f32(h));
                    continue;
                }
                const float s = W.scale[size_t(r / bm) * size_t(W.s_cols) + size_t(c / bn)];
                w[size_t(c)] = W.dt == ref::WDType::I8 ? double(_Float16(float(int8_t(W.p[i])) * s))
                                                       : double(ref::fp8_e4m3_decode(W.p[i])) * double(s);
            }
            for (int t = 0; t < n; ++t) {
                double a = 0;
                for (int c = 0; c < C; ++c) a += double(X[size_t(t) * size_t(C) + size_t(c)]) * w[size_t(c)];
                Y[size_t(t) * size_t(R) + size_t(r)] = float(a);
            }
        }
        return Y;
    };
    struct Case { int R, C; };
    // row tails of the 128-row tile, split K 1..8, C = 96 .. 3072
    const std::vector<Case> cases = {{4, 256}, {100, 768}, {136, 96}, {300, 3072}, {1536, 3072}, {16640, 256}};
    Err r_ex, r_i8, t_ex, t_i8;
    int det = 0, indep = 0, routes = 0, ncase = 0;
    for (const Case& cs : cases) {
        const int R = cs.R, C = cs.C, Gp = std::gcd(128, C);
        const size_t RC = size_t(R) * size_t(C);
        Pages &wi = reg(pages(RC)), &si = reg(pages(size_t(R) * size_t(C / Gp) * 4)), &wf = reg(pages(RC)),
              &sf = reg(pages(size_t(R) * size_t(C / 32) * 4)), &wb = reg(pages(RC * 2)), &xp = reg(pages(size_t(17) * size_t(C) * 4 + 16));
        float* X = reinterpret_cast<float*>(xp.p);
        const std::vector<float> xv = G.vec(size_t(17) * size_t(C) + 4);
        std::copy(xv.begin(), xv.end(), X);
        const std::vector<uint8_t> w = rand_bf16(G, RC, 0.02f);
        std::memcpy(wb.p, w.data(), w.size());
        ref::quantize_i8_rows(wb.p, R, C, Gp, reinterpret_cast<int8_t*>(wi.p), reinterpret_cast<float*>(si.p));
        float* fsc = reinterpret_cast<float*>(sf.p);
        for (int r = 0; r < R; ++r)
            for (int b = 0; b < C / 32; ++b) {
                float blk[32];
                for (float& x : blk) x = G() * 0.02f;
                fsc[size_t(r) * size_t(C / 32) + size_t(b)] = ref::quantize_group(blk, 32, wf.p + size_t(r) * size_t(C) + size_t(b) * 32);
            }
        const std::vector<ref::DenseW> Ws = {{wi.p, ref::WDType::I8, R, C, reinterpret_cast<float*>(si.p), R, C / Gp, true},
                                             {wf.p, ref::WDType::F8E4M3, R, C, fsc, R, C / 32, true},
                                             {wb.p, ref::WDType::BF16, R, C, nullptr, 1, 1, true}};
        for (const ref::DenseW& W : Ws) {
            const size_t LR = size_t(R);
            const std::vector<float> y15 = run(*sm, W, X, 15);
            const bool i8 = W.dt == ref::WDType::I8;
            for (int n : {5, 7, 15}) {
                const std::vector<float> y = n == 15 ? y15 : run(*sm, W, X, n);
                ++ncase;
                (i8 ? r_i8 : r_ex).merge(cmp(y, ref_mm(W, X, n)));
                (i8 ? t_i8 : t_ex).merge(cmp(y, run(*tb, W, X, n)));
                det += y == run(*sm, W, X, n);
                const std::vector<float> yo = run(*sm, W, X + size_t(2) * size_t(C), 5);   // tokens 2..6, another call
                indep += std::equal(y.begin(), y.end(), y15.begin()) &&
                         std::equal(yo.begin(), yo.end(), y15.begin() + long(2 * LR));
            }
            routes += run(*sm, W, X, 4) == run(*base, W, X, 4) && run(*sm, W, X, 16) == run(*base, W, X, 16) &&
                      run(*sm, W, X, 7) != run(*base, W, X, 7) && run(*sm, W, X + 1, 7) == run(*base, W, X + 1, 7) &&
                      run(*only, W, X, 7) == run(*sm, W, X, 7) && run(*only, W, X, 17) == run(*tb, W, X, 17) &&
                      run(*only, W, X, 16) != run(*tb, W, X, 16);
        }
        // grouped and fused-epilogue entry points: the route per weight, the same bits
        const ref::DenseW* gw[3] = {&Ws[0], &Ws[1], &Ws[2]};
        std::vector<float> gy[3];
        float* gp[3];
        for (int i = 0; i < 3; ++i) gy[i].assign(size_t(7) * size_t(R), 0.f), gp[i] = gy[i].data();
        sm->matmul_group(gw, gp, 3, X, 7);
        bool same = true;
        for (int i = 0; i < 3; ++i) same &= gy[i] == run(*sm, *gw[i], X, 7);
        MatmulEpilogue ep;
        std::vector<float> ye(size_t(7) * size_t(R), 0.f), add = G.vec(size_t(7) * size_t(R)), out(ye), want = run(*sm, Ws[0], X, 7);
        ep.add = add.data();
        ep.add_out = out.data();
        sm->matmul_ep(Ws[0], X, 7, ye.data(), ep);
        for (size_t i = 0; i < want.size(); ++i) same &= ye[i] == want[i] && out[i] == add[i] + want[i];
        CHECK(same);
    }
    CHECK(det == ncase && indep == ncase && routes == int(cases.size()) * 3);
    CHECK(r_ex.max_rel < 1e-4 && r_ex.l2 < 1e-5 && r_i8.max_rel < 1e-4 && r_i8.l2 < 1e-5 && t_ex.l2 < 1e-5 && t_i8.l2 < 1e-3);
    std::printf("    16 x 128 tiles [rows 4..16640 x cols 96..3072] int8 / fp8 / bf16, n in {5,7,15}: %d cases\n      vs f64 "
                "reference rel-L2 %.1e (exact W), %.1e (int8); vs TB kernels %.1e, %.1e\n      repeat bitwise %d/%d; token "
                "independent of its call %d/%d; routing (n 4 / 16 / 17, unaligned, dense_min 0) %d/%zu\n",
                ncase, r_ex.l2, r_i8.l2, t_ex.l2, t_i8.l2, det, ncase, indep, ncase, routes, cases.size() * 3);

    const std::string dir = dir_of("model");
    WeightStore ws(dir);
    const ModelParams p = ModelParams::load(dir + "/params.json");
    const int V = p.vocab_size;
    auto q = [](bool on) {
        EngineConfig c = cfg_of(BackendKind::Metal, 64);
        c.dense_quant = DenseQuant::Int8;
        c.dense_wide = true;
        c.lm_head = LmHead::Int8;
        c.backend_opts.mma_dense_small = on ? 6 : 0;
        c.backend_opts.mma_experts_min = on ? 5 : 0;
        return c;
    };
    NemoModel m0(ws, dir, p, q(false)), m1(ws, dir, p, q(true));
    CHECK(m1.backend().mma_dense_small() == 6 && m1.backend().mma_experts_min() == 5);
    const std::vector<int32_t> prompt = make_prompt(48, 515, V), tail = make_prompt(7, 99, V);
    std::vector<float> lg[2], after[2];
    NemoModel* ms[2] = {&m0, &m1};
    for (int v = 0; v < 2; ++v) {
        std::vector<float> hid;
        ms[v]->prefill(prompt, 0);
        ms[v]->snapshot_gdp(0);
        ms[v]->forward_verify(tail.data(), 7, 0, &lg[v], &hid);
        ms[v]->rollback_verify(0, 3);
        after[v] = ms[v]->decode_step(0, tail[3]);
    }
    const Err ev = cmp(lg[1], lg[0]), ea = cmp(after[1], after[0]);
    CHECK(lg[0] != lg[1] && ev.max_rel < kFlipElem && ev.l2 < kFlipL2 && ea.max_rel < kFlipElem && ea.l2 < kFlipL2);
    bool rep = true;
    uint64_t deep = 0;
    std::vector<int32_t> loop = prompt;   // prompt + its own greedy continuation + prompt: lookup has something to repeat
    {
        const Trace t = run_trace(m1, 0, prompt, 24);
        loop.insert(loop.end(), t.tokens.begin(), t.tokens.end());
        loop.insert(loop.end(), prompt.begin(), prompt.end());
    }
    for (const SamplerParams& sp : {SamplerParams{0.f, 1.f, 0.f}, SamplerParams{}}) {
        std::vector<int32_t> out[2];
        for (std::vector<int32_t>& o : out) {
            LookupSession sess(m1, 0, sp, 3, 1);
            Sampler first(sp, 3);
            o = sess.start(loop, first);
            MtpDecoder dec(sess, V, 5, 6);
            while (o.size() < loop.size() + 40) dec.step(o);
            deep += dec.stats().drafted;
        }
        rep &= out[0] == out[1];
    }
    CHECK(rep && deep > 0);
    std::printf("    model (int8, dense from 6, experts from 5 tokens): 7-token verify vs SIMD kernels max rel %.2e rel-L2 %.2e, next "
                "step after a rollback %.2e; lookup runs repeat bitwise %s (%llu drafts)\n",
                ev.max_rel, ev.l2, ea.l2, rep ? "yes" : "NO", static_cast<unsigned long long>(deep));
}

static void test_prefix_ckpt() {
    const std::string dir = dir_of("model");
    WeightStore ws(dir);
    const ModelParams p = ModelParams::load(dir + "/params.json");
    const int V = p.vocab_size;
    const size_t LB = size_t(V) * sizeof(float);
    auto cat = [](const std::vector<int32_t>& a, size_t n, const std::vector<int32_t>& b) {
        std::vector<int32_t> v(a.begin(), a.begin() + long(n));
        v.insert(v.end(), b.begin(), b.end());
        return v;
    };
    // (A) the serve config: int8 + wide dense -> tensor-unit projections for pieces >= 16 tokens
    //     (when the device has them), chunk 32
    auto real = [](int ckpt) {
        EngineConfig c = cfg_of(BackendKind::Metal, 32);
        c.dense_quant = DenseQuant::Int8;
        c.dense_wide = true;
        c.prefix_checkpoints = ckpt;
        return c;
    };
    NemoModel m(ws, dir, p, real(3)), ref(ws, dir, p, real(0));
    const int mp = m.split_min_piece();
    CHECK(mp == std::max(1, m.backend().mma_dense_min()));
    CHECK(m.gdp_state().n_slots() == 2 * 2 + 2 * 3 && m.prefix_checkpoint_bytes() == uint64_t(6) * m.gdp_state().slot_stride());
    const std::vector<int32_t> P = make_prompt(96, 601, V);
    // hints 50 / 75 leave pieces of 18 / 25 tokens: legal splits for min piece 16; tail save = 75
    const CkptPrefillPlan pl = plan_checkpoint_prefill(0, 96, 32, mp, {50, 75}, 8);
    CHECK(pl.splits == (std::vector<int64_t>{50, 75}) && pl.saves == (std::vector<int64_t>{50, 75}));
    const std::vector<float> ls = m.prefill_split(P, 0, pl.splits, pl.saves);
    const std::vector<float> lr = ref.prefill(P, 0);
    const bool split_eq = same_bits(ls.data(), lr.data(), LB) && state_equal(m, 0, ref, 0, 96);
    CHECK(split_eq);
    // a hint 6 tokens before the end (a short last message): the planner drops splits whose last
    // piece would leave the route (min piece 16: none kept, saves on the grid); bitwise either way
    bool near_end_eq = false, naive_eq = false;
    {
        const CkptPrefillPlan pe = plan_checkpoint_prefill(0, 96, 32, mp, {50, 90}, 8);
        CHECK(mp == 1 || (pe.splits.empty() && pe.saves == (std::vector<int64_t>{32, 64})));
        const std::vector<float> le = m.prefill_split(P, 1, pe.splits, pe.saves);
        near_end_eq = same_bits(le.data(), lr.data(), LB) && state_equal(m, 1, ref, 0, 96);
        m.reset(1);
        const std::vector<float> ln = m.prefill_split(P, 1, {50, 82}, {});   // last piece of 14 tokens
        naive_eq = same_bits(ln.data(), lr.data(), LB);
        m.reset(1);
    }
    CHECK(near_end_eq);
    int32_t t = argmax(ls.data(), V);
    for (int i = 0; i < 4; ++i) t = argmax(m.decode_step(0, t).data(), V);   // the reply: pos 100
    const int i75 = m.prefix_checkpoint_find(0, 80);
    CHECK(i75 >= 0 && m.prefix_checkpoint_pos(0, i75) == 75);
    m.prefix_checkpoint_restore(0, i75);
    CHECK(m.pos(0) == 75 && m.prefix_checkpoint_positions(0) == (std::vector<int64_t>{50, 75}));
    // a 53-token tail: 75 + 53 = 128 = 4 full chunks for the fresh prefill; the tail's pieces
    // (32 + 21) take the same route -> bitwise, decode included
    const std::vector<int32_t> Q = make_prompt(53, 602, V);
    const std::vector<float> lk = m.prefill(Q, 0);
    ref.reset(1);
    const std::vector<float> lf = ref.prefill(cat(P, 75, Q), 1);
    bool tail_eq = same_bits(lk.data(), lf.data(), LB) && state_equal(m, 0, ref, 1, 128);
    int32_t a = argmax(lk.data(), V), b = argmax(lf.data(), V);
    for (int i = 0; i < 4; ++i) {
        const std::vector<float> x = m.decode_step(0, a), y = ref.decode_step(1, b);
        tail_eq &= same_bits(x.data(), y.data(), LB);
        a = argmax(x.data(), V);
        b = argmax(y.data(), V);
    }
    CHECK(tail_eq);
    // why the planner snaps: an unsnapped 5-token piece moves those tokens to the TB kernels
    // (informational; bitwise only when the device has no tensor-unit route)
    m.reset(0);
    const std::vector<float> lu = m.prefill_split(P, 0, {37}, {});
    const bool unsnapped_eq = same_bits(lu.data(), lr.data(), LB);
    std::printf("    serve config (int8 + wide, chunk 32, min piece %d = %s): split prefill at 50/75 == prefill bitwise %s; "
                "restore 75 after 4 decoded + 53-token tail + 4 decode == fresh prefill of 128 bitwise %s;\n"
                "      hints 50/90 planned == prefill bitwise %s; unplanned splits: at 37 (5-token piece) bitwise %s, "
                "at 50/82 (14-token last piece) bitwise %s\n",
                mp, mp > 1 ? "tensor units" : "TB kernels only", split_eq ? "yes" : "NO", tail_eq ? "yes" : "NO",
                near_end_eq ? "yes" : "NO", unsnapped_eq ? "yes" : "no (expected with tensor units)",
                naive_eq ? "yes" : "no (expected with tensor units)");

    // (B) TB route (exact dense, chunk 8): every piece length is bitwise. The template-tail case
    //     (common = |A| - 2) through the tail checkpoint, then spec-verify isolation on the GPU copies.
    EngineConfig ct = cfg_of(BackendKind::Metal, 8);
    ct.prefix_checkpoints = 2;
    NemoModel mt(ws, dir, p, ct), rt(ws, dir, p, cfg_of(BackendKind::Metal, 8));
    const std::vector<int32_t> A = make_prompt(70, 603, V);
    const CkptPrefillPlan pa = plan_checkpoint_prefill(0, 70, 8, mt.split_min_piece(), {}, 8);
    CHECK(pa.splits.empty() && pa.saves == (std::vector<int64_t>{56}));
    const std::vector<float> la = mt.prefill_split(A, 0, pa.splits, pa.saves);
    t = argmax(la.data(), V);
    for (int i = 0; i < 3; ++i) t = argmax(mt.decode_step(0, t).data(), V);
    const std::vector<int32_t> B = cat(A, 68, make_prompt(5, 604, V));
    const int i56 = mt.prefix_checkpoint_find(0, 68);
    CHECK(i56 >= 0 && mt.prefix_checkpoint_pos(0, i56) == 56);
    mt.prefix_checkpoint_restore(0, i56);
    const std::vector<float> lb = mt.prefill(std::vector<int32_t>(B.begin() + 56, B.end()), 0);
    const std::vector<float> lbf = rt.prefill(B, 0);
    const bool two_tok = same_bits(lb.data(), lbf.data(), LB) && state_equal(mt, 0, rt, 0, 73);
    CHECK(two_tok);
    // spec verify between a save and its restore: the checkpoint survives; checkpoint traffic
    // between snapshot_gdp and restore_gdp: the scratch survives
    const int ic = mt.prefix_checkpoint_save(0);   // at 73
    mt.snapshot_gdp(0);
    const std::vector<int32_t> d = make_prompt(3, 605, V);
    std::vector<float> vl, vh;
    mt.forward_verify(d.data(), 3, 0, &vl, &vh);
    mt.rollback_verify(0, 1);
    for (int i = 0; i < 3; ++i) mt.decode_step(0, d[2]);
    mt.prefix_checkpoint_restore(0, ic);
    bool iso = state_equal(mt, 0, rt, 0, 73);
    mt.prefill(make_prompt(4, 606, V), 0);   // 77
    mt.snapshot_gdp(0);
    const GdpStateStore& g = mt.gdp_state();
    const std::vector<uint8_t> y(g.block(0, 0), g.block(0, 0) + g.slot_stride());
    mt.prefix_checkpoint_save(0);
    mt.prefill(make_prompt(9, 607, V), 0);
    mt.prefix_checkpoint_save(0);   // evicts (N = 2)
    mt.prefix_checkpoint_restore(0, mt.prefix_checkpoint_find(0, 80));
    mt.restore_gdp(0);
    iso &= same_bits(g.block(0, 0), y.data(), y.size());
    CHECK(iso);
    const NemoModel::PrefixCkptStats& st = mt.prefix_checkpoint_stats();
    std::printf("    TB route (chunk 8): common = |A| - 2 = 68 -> tail checkpoint 56 + 17-token re-prefill == fresh prefill bitwise %s;\n"
                "      verify scratch / checkpoint isolation %s; %llu saves, %llu restores, %llu evictions, GPU copy of %.0f KB: "
                "save %.3f ms, restore %.3f ms (mean)\n",
                two_tok ? "yes" : "NO", iso ? "yes" : "NO", (unsigned long long)st.saves, (unsigned long long)st.restores,
                (unsigned long long)st.evictions, double(g.slot_stride()) / 1024.0, st.save_us / 1000.0 / double(std::max<uint64_t>(1, st.saves)),
                st.restore_us / 1000.0 / double(std::max<uint64_t>(1, st.restores)));
}

// perf2-ckpt-auto: prefix checkpoints under --spec auto on Metal (tests/auto_ckpt_check.hpp).
// (A) TB route (chunk 8; the planner snaps hints to the grid when the device has tensor units):
//     every case, interrupt included, bitwise. (B) the serve config (int8 + wide dense, chunk 32,
//     tensor-unit projections for >= 16 rows): lengths chosen so that every forward AND every
//     MTP-row batch of the planned / resumed prefills and of the fresh cold prefills is >= 16
//     rows (the route class of the unplanned prefill; REPORT-perf2-ckpt-auto.md §7.1) -- then
//     path k is bitwise a fresh prefill there too.
static void test_metal_auto_prefix_ckpt() {
    const std::string dir = dir_of("model");
    WeightStore ws(dir);
    const ModelParams p = ModelParams::load(dir + "/params.json");
    const int V = p.vocab_size;
    {
        StopAtObserver stop;
        EngineConfig c = cfg_of(BackendKind::Metal, 8);
        c.gdp_prefix_bank = true;
        c.prefix_checkpoints = 4;
        c.observer = &stop;
        NemoModel m(ws, dir, p, c);
        CHECK(m.has_mtp() && m.prefix_snapshots() && m.gdp_state().n_slots() == 2 * 2 + 2 * 4 + 2);
        std::printf("    (A) TB route, chunk 8:\n");
        AutoCkptSpec sp;
        sp.p1 = make_prompt(61, 81, V);
        sp.hints = {20, 37};
        sp.c2 = 45;
        sp.t2 = make_prompt(20, 82, V);
        sp.hints2 = {37, 50};
        sp.c3 = 30;
        sp.t3 = make_prompt(15, 83, V);
        sp.xb = make_prompt(9, 84, V);
        CHECK(auto_ckpt_matches_fresh(m, sp, &stop));
        CHECK(m.arena().pinned_slots() == 0 && m.arena().check_invariants().empty());
    }
    {
        EngineConfig c = cfg_of(BackendKind::Metal, 32);
        c.dense_quant = DenseQuant::Int8;
        c.dense_wide = true;
        c.gdp_prefix_bank = true;
        c.prefix_checkpoints = 4;
        NemoModel m(ws, dir, p, c);
        std::printf("    (B) serve config (int8 + wide, chunk 32, min piece %d = %s):\n", m.split_min_piece(),
                    m.split_min_piece() > 1 ? "tensor units" : "TB kernels only");
        AutoCkptSpec sp;
        sp.p1 = make_prompt(96, 611, V);     // hints 50 / 75: pieces 32 18 25 21 (unsplit 32 x 3)
        sp.hints = {50, 75};
        sp.c2 = 80;                          // -> 75; resume 75..128: pieces 25 + 28 (fresh 32 x 4)
        sp.t2 = make_prompt(48, 612, V);
        sp.hints2 = {75, 100};
        sp.c3 = 60;                          // -> 50; resume 50..114: 32 + 32 (fresh 32 x 3 + 18)
        sp.t3 = make_prompt(54, 613, V);
        sp.xb = make_prompt(32, 614, V);     // path b: 128..160, one 32-token forward
        CHECK(auto_ckpt_matches_fresh(m, sp, nullptr));
        // The caveat (informational, as the plain suite's unplanned splits): a 112-token prompt
        // resumed at 50 forwards 32 + 30 (trunk: same tensor-unit class as the fresh 32 x 3 + 16 ->
        // bitwise, CHECKed), but its last MTP batch has 29 rows where the fresh prefill's has 15
        // (TB route): MTP rows 96..110 round differently -> drafts, never the target logits.
        {
            using namespace auto_resume_detail;
            const int mp = m.split_min_piece();
            const SamplerParams greedy{0.f, 1.f, 0.f};
            const std::vector<int32_t> A = make_prompt(96, 621, V);
            const CkptPrefillPlan pa = plan_checkpoint_prefill(0, 96, 32, mp, {50, 75}, 8);   // pieces 32 18 25 21
            m.reset(0);
            m.reset(1);
            Sampler f0(greedy, 1), f1(greedy, 1), d0(greedy, 2), d1(greedy, 2);
            make(m, 0, greedy, 3)->start(A, f0, 0, nullptr, &pa);
            const int i50 = m.prefix_checkpoint_find(0, 60, true);
            CHECK(i50 >= 0 && m.prefix_checkpoint_pos(0, i50) == 50);
            m.prefix_checkpoint_restore(0, i50);
            std::vector<int32_t> B(A.begin(), A.begin() + 60);
            const std::vector<int32_t> tb = make_prompt(52, 622, V);
            B.insert(B.end(), tb.begin(), tb.end());
            const CkptPrefillPlan pb = plan_checkpoint_prefill(50, 112, 32, mp, {}, 8);
            auto s0 = make(m, 0, greedy, 4), s1 = make(m, 1, greedy, 4);
            std::vector<int32_t> q0 = s0->start(B, f0, 50, nullptr, &pb);
            const std::vector<float> l0 = m.last_logits();
            std::vector<int32_t> q1 = s1->start(B, f1);
            const bool trunk = bitwise(l0, m.last_logits()) && main_caches_equal(m, 0, 1, 112) && m.last_hidden(0) == m.last_hidden(1);
            const bool rows = mtp_rows_equal(m, 0, 1, 111);
            while (q0.size() < B.size() + 12) s0->step(q0, d0);
            while (q1.size() < B.size() + 12) s1->step(q1, d1);
            CHECK(trunk);
            std::printf("    caveat: resume 50 -> 112 (fresh: last MTP batch 15 rows, resumed: 29): trunk + logits bitwise %s, "
                        "MTP rows bitwise %s, 12-token greedy transcript %s\n",
                        trunk ? "yes" : "NO", rows ? "yes" : (mp > 1 ? "no (expected with tensor units)" : "NO"),
                        q0 == q1 ? "identical" : "differs (near-tie flip after a different draft)");
            m.reset(0);
            m.reset(1);
        }
        CHECK(m.arena().pinned_slots() == 0 && m.arena().check_invariants().empty());
    }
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
// 6. timing table (synthetic model): CPU vs Metal one-command-buffer-per-op vs Metal batched
// =====================================================================================
// Forwards every op to an inner Metal backend but NOT set_deferred(): the inner backend
// stays synchronous -- one command buffer + one wait per op, the pre-batching execution.
struct SyncMetal final : Backend {
    std::unique_ptr<Backend> b = make_backend(BackendKind::Metal, metal_opts());
    BackendKind kind() const override { return BackendKind::Metal; }
    void register_region(const void* p, size_t l) override { b->register_region(p, l); }
    void register_const(const void* p, size_t l) override { b->register_const(p, l); }
    BatchStats batch_stats() const override { return b->batch_stats(); }
    void check_dims(const ref::GdpDims& g, const ref::DsaDims& d) const override { b->check_dims(g, d); }
    int expert_batch() const override { return b->expert_batch(); }
    void matmul(const ref::DenseW& W, const float* X, int n, float* Y) override { b->matmul(W, X, n, Y); }
    void gdp_mixer(const ref::GdpDims& d, const ref::GdpParams& p, int n, const GdpProj& in, ref::GdpState s, float* y) override {
        b->gdp_mixer(d, p, n, in, s, y);
    }
    void dsa_kv_append(const ref::DsaDims& d, int n, const float* k, const float* v, uint8_t* kr, uint8_t* vr, size_t rb,
                       float f) override {
        b->dsa_kv_append(d, n, k, v, kr, vr, rb, f);
    }
    void dsa_indexer_k_append(const ref::DsaDims& d, int n, const float* kr, const float* w, const float* bb, float e,
                              uint8_t* k, float* sc) override {
        b->dsa_indexer_k_append(d, n, kr, w, bb, e, k, sc);
    }
    void dsa_indexer_topk(const ref::DsaDims& d, int n, int64_t p0, const float* q, const float* w, const uint8_t* k,
                          const float* sc, int32_t* idx) override {
        b->dsa_indexer_topk(d, n, p0, q, w, k, sc, idx);
    }
    void dsa_sparse_mqa(const ref::DsaDims& d, int n, int64_t p0, const float* q, const uint8_t* k, const uint8_t* v,
                        size_t rb, const int32_t* idx, float* o) override {
        b->dsa_sparse_mqa(d, n, p0, q, k, v, rb, idx, o);
    }
    void experts(const ExpertShape& sh, const ExpertCall* cl, int nc) override { b->experts(sh, cl, nc); }
    void wide_read_norm(int n, int S, int D, const float* st, const float* lg, const float* w, float eps, float* o) override {
        b->wide_read_norm(n, S, D, st, lg, w, eps, o);
    }
    void wide_write(int n, int S, int D, float* st, const float* wl, const float* rl, float mf, const float* u) override {
        b->wide_write(n, S, D, st, wl, rl, mf, u);
    }
    void rmsnorm(int n, int D, const float* x, const float* w, float eps, float* o) override { b->rmsnorm(n, D, x, w, eps, o); }
    void layer_norm(int n, int D, const float* x, const float* w, const float* bb, float eps, float* o) override {
        b->layer_norm(n, D, x, w, bb, eps, o);
    }
    void ffn_act(size_t c, float cl, float* h) override { b->ffn_act(c, cl, h); }
    void add(size_t c, const float* x, const float* y, float* o) override { b->add(c, x, y, o); }
    void moe_combine(int n, int L, int nc, const int32_t* t, const float* w, const float* y, float* r) override {
        b->moe_combine(n, L, nc, t, w, y, r);
    }
};

// GPU time per op class: op sequence numbers -> the layer kind active when the op was issued
// (layer_begin / attribute_begin), joined with the backend's per-op GPU times.
struct GpuClassTimer final : ForwardObserver {
    Backend* be = nullptr;
    std::vector<std::pair<uint64_t, int>> marks;   // (op_seq before the next op, kind or -1)
    std::vector<int> stack;
    void mark(int k) { marks.emplace_back(be->op_seq(), k); }
    void layer_begin(int, int, LayerKind k, int) override { mark(int(k)); }
    void layer_end(int, int, LayerKind, int, double) override { mark(-1); }
    void attribute_begin(int, LayerKind k) override {
        stack.push_back(marks.empty() ? -1 : marks.back().second);
        mark(int(k));
    }
    void attribute_end() override {
        mark(stack.back());
        stack.pop_back();
    }
    // accumulate us per kind (index kN = unattributed) over the ops timed since the last call
    void collect(double* us) {
        std::vector<Backend::OpTime> t;
        be->take_op_times(t);
        size_t m = 0;
        for (const Backend::OpTime& o : t) {   // seqs ascending; mark b covers ops with seq > b
            while (m + 1 < marks.size() && marks[m + 1].first < o.seq) ++m;
            const int k = m < marks.size() && marks[m].first < o.seq ? marks[m].second : -1;
            us[k < 0 ? OpProfile::kN : k] += o.us;
        }
        marks.clear();
    }
};

static void test_timing() {
    const std::string dir = dir_of("model");
    WeightStore ws(dir);
    const ModelParams p = ModelParams::load(dir + "/params.json");
    const std::vector<int32_t> prompt = make_prompt(64, 3, p.vocab_size);
    enum { Cpu, Sync, Batched, kCfg };
    OpProfile pre[kCfg], dec[kCfg];
    double fwd_pre[kCfg] = {}, fwd_dec[kCfg] = {};
    double gpu_pre[OpProfile::kN + 1] = {}, gpu_dec[OpProfile::kN + 1] = {};
    Backend::BatchStats bs_pre[kCfg], bs_dec[kCfg];
    const int DEC = 16, REP = 3;
    auto sub = [](const Backend::BatchStats& a, const Backend::BatchStats& b) {
        return Backend::BatchStats{a.ops - b.ops, a.dispatches - b.dispatches, a.command_buffers - b.command_buffers,
                                   a.waits - b.waits};
    };
    for (int b = 0; b < kCfg; ++b) {
        EngineConfig cfg = cfg_of(b == Cpu ? BackendKind::Cpu : BackendKind::Metal, 64);
        cfg.profile = true;
        cfg.arena_budget = 512ull * 16384;   // all experts resident after warm-up: time compute, not pread
        if (b == Sync) cfg.backend_factory = [] { return std::unique_ptr<Backend>(new SyncMetal); };
        NemoModel m(ws, dir, p, cfg);
        m.prefill(prompt, 0);                 // warm-up (pipelines, page faults, arena)
        fwd_pre[b] = fwd_dec[b] = 1e30;
        for (int r = 0; r < REP; ++r) {      // best of REP (wall clock, shared machine)
            m.reset(0);
            m.clear_profile();
            Backend::BatchStats s0 = m.backend().batch_stats();
            auto t0 = std::chrono::steady_clock::now();
            const std::vector<float>* lg = &m.prefill(prompt, 0);
            const double tp = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            Backend::BatchStats s1 = m.backend().batch_stats();
            const OpProfile pp = m.profile();
            m.clear_profile();
            t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < DEC; ++i) lg = &m.decode_step(0, argmax(lg->data(), p.vocab_size));
            const double td = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / DEC;
            if (tp < fwd_pre[b]) { fwd_pre[b] = tp; pre[b] = pp; bs_pre[b] = sub(s1, s0); }
            if (td < fwd_dec[b]) { fwd_dec[b] = td; dec[b] = m.profile(); bs_dec[b] = sub(m.backend().batch_stats(), s1); }
        }
    }
    {   // batched Metal with per-op GPU timestamps (one encoder per op: slower; separate run)
        GpuClassTimer obs;
        EngineConfig cfg = cfg_of(BackendKind::Metal, 64);
        cfg.arena_budget = 512ull * 16384;
        cfg.observer = &obs;
        NemoModel m(ws, dir, p, cfg);
        obs.be = &m.backend();
        CHECK(m.backend().device_timing());
        m.prefill(prompt, 0);
        m.backend().set_op_timing(true);
        m.reset(0);
        double junk[OpProfile::kN + 1] = {};
        obs.collect(junk);
        const std::vector<float>* lg = &m.prefill(prompt, 0);
        obs.collect(gpu_pre);
        for (int i = 0; i < DEC; ++i) lg = &m.decode_step(0, argmax(lg->data(), p.vocab_size));
        obs.collect(gpu_dec);
        for (double& x : gpu_dec) x /= DEC;
        m.backend().set_op_timing(false);
    }
    std::printf("    us per forward by op class (prefill 64 tokens / one decode step), synthetic model, best of %d:\n"
                "      cpu = host wall; mtl/op = one command buffer + wait per op (wall); mtl batched = GPU busy\n"
                "      time from per-op timestamps (layer wall time is only host issue time when batched)\n", REP);
    std::printf("    %-9s | %10s %10s %10s | %9s %9s %9s\n", "op class", "pre cpu", "pre mtl/op", "pre gpu", "dec cpu", "dec mtl/op",
                "dec gpu");
    for (int k = 0; k <= OpProfile::kN; ++k) {
        if (k == OpProfile::MtpHead) continue;
        std::printf("    %-9s | %10.0f %10.0f %10.0f | %9.0f %9.0f %9.0f\n", k == OpProfile::kN ? "other" : OpProfile::name(k),
                    k < OpProfile::kN ? pre[Cpu].us[k] : 0.0, k < OpProfile::kN ? pre[Sync].us[k] : 0.0, gpu_pre[k],
                    k < OpProfile::kN ? dec[Cpu].us[k] / DEC : 0.0, k < OpProfile::kN ? dec[Sync].us[k] / DEC : 0.0, gpu_dec[k]);
    }
    double gsum_p = 0, gsum_d = 0;
    for (int k = 0; k <= OpProfile::kN; ++k) gsum_p += gpu_pre[k], gsum_d += gpu_dec[k];
    std::printf("    %-9s | %10s %10s %10.0f | %9s %9s %9.0f\n", "gpu sum", "", "", gsum_p, "", "", gsum_d);
    std::printf("    forward wall us: prefill64 cpu %.0f, mtl/op %.0f, mtl batched %.0f | decode cpu %.0f, mtl/op %.0f, "
                "mtl batched %.0f\n", fwd_pre[Cpu], fwd_pre[Sync], fwd_pre[Batched], fwd_dec[Cpu], fwd_dec[Sync], fwd_dec[Batched]);
    std::printf("    decode metal/cpu wall ratio: per-op %.2f, batched %.2f\n", fwd_dec[Sync] / fwd_dec[Cpu],
                fwd_dec[Batched] / fwd_dec[Cpu]);
    for (int b : {Sync, Batched})
        std::printf("    %-11s per decode step: %5.0f ops, %5.0f dispatches, %4.0f command buffers, %4.0f waits"
                    " (prefill64: %llu cbs, %llu waits)\n", b == Sync ? "mtl/op" : "mtl batched", double(bs_dec[b].ops) / DEC,
                    double(bs_dec[b].dispatches) / DEC, double(bs_dec[b].command_buffers) / DEC, double(bs_dec[b].waits) / DEC,
                    (unsigned long long)bs_pre[b].command_buffers, (unsigned long long)bs_pre[b].waits);
    const int moe = int(pre[Sync].calls[OpProfile::MoeFfn]);
    CHECK(pre[Sync].calls[OpProfile::GdpMixer] == 32 && pre[Sync].calls[OpProfile::DsaMixer] == 8 && moe == 28);
    // batched: one routing wait per MoE layer + the readout flush (+ slack); per-op: one per op.
    // Command buffers: per MoE layer router/down | mixer + shared expert | experts (+ tail)
    CHECK(bs_dec[Batched].waits <= uint64_t(DEC) * uint64_t(moe + 3) && bs_dec[Sync].waits >= bs_dec[Sync].ops * 9 / 10);
    CHECK(bs_dec[Batched].command_buffers <= uint64_t(DEC) * uint64_t(3 * moe + 4));
    CHECK(fwd_dec[Batched] < fwd_dec[Sync]);
}


// =====================================================================================
// experts-kernel round: the wide MXFP4 batched/grouped kernels must stay BITWISE the
// original per-call kernel (mxfp4_matvec_f32). Real expert geometry (H 4096, L 768,
// span 3,342,336 B), edge ue8m0 scales (0, 1, 240, 241, 254, 255 NaN), 16B-unaligned x
// pointers (scalar x fallback), and grouped tiles 2 / 4 / 8 vs the batched kernel.
// =====================================================================================
static void test_experts_wide() {
    const int H = 4096, L = 768;
    ExpertShape es;
    es.hidden = H; es.latent = L; es.clamp = 16.f;
    es.w1 = 0; es.w1s = uint64_t(H) * L / 2; es.w2 = es.w1s + uint64_t(H) * L / 32;
    es.w2s = es.w2 + uint64_t(L) * H / 2;
    const size_t span = size_t(es.w2s) + size_t(L) * H / 32;
    CHECK(span == 3342336);
    const int NC = 8;
    Pages arena(span * 2), xs(size_t(NC + 2) * L * 4), xs2(size_t(NC + 2) * L * 4), ys(size_t(NC) * L * 4 * 4);
    Rng r(31);
    for (size_t i = 0; i < arena.n; ++i) arena.p[i] = uint8_t(r.next());
    for (int e = 0; e < 2; ++e) {
        uint8_t* sp = arena.p + size_t(e) * span;
        auto fill = [&](uint64_t off, int cnt) {
            for (int i = 0; i < cnt; ++i) {
                uint8_t v = uint8_t(122 + r.next() % 4);
                if (i % 13 == 5) v = 0;       // 2^-127 (subnormal scale)
                else if (i % 17 == 7) v = 1;  // 2^-126
                else if (i % 19 == 3) v = 240; // max folded exponent
                else if (i % 23 == 11) v = 241; // folded would overflow -> slow path
                else if (i % 29 == 2) v = 254; // huge
                else if (i % 31 == 9) v = 255; // NaN
                sp[off + size_t(i)] = v;
            }
        };
        fill(es.w1s, H * L / 32);
        fill(es.w2s, L * H / 32);
    }
    const std::vector<float> x = Gauss(47).vec(size_t(32) * L);   // >= largest grouped call list (31)
    std::memcpy(xs.p, x.data(), size_t(NC + 2) * L * 4);
    std::memcpy(xs2.p, x.data(), size_t(NC + 2) * L * 4);
    // batched path config
    auto mt_b = make_backend(BackendKind::Metal, metal_opts());
    BackendOptions off = metal_opts();
    off.group_experts = false;
    auto mt_p = make_backend(BackendKind::Metal, off);
    for (Pages* pp : {&arena, &xs, &xs2, &ys}) { mt_b->register_region(pp->p, pp->n); mt_p->register_region(pp->p, pp->n); }
    float* yb = reinterpret_cast<float*>(ys.p);
    float* yp = yb + size_t(NC) * L;
    std::vector<ExpertCall> cb, cp;
    for (int i = 0; i < NC; ++i) {
        const uint8_t* sp = arena.p + size_t(i % 2) * span;
        // odd calls use an intentionally 16B-unaligned x pointer (4B aligned -> legal)
        float* xb0 = reinterpret_cast<float*>(xs.p) + size_t(i) * L + (i % 2 ? 1 : 0);
        float* xb1 = reinterpret_cast<float*>((i % 2 ? xs2 : xs).p) + size_t(i) * L + (i % 2 ? 1 : 0);
        cb.push_back({sp, xb0, yb + size_t(i) * L});
        cp.push_back({sp, xb1, yp + size_t(i) * L});
    }
    const auto d0 = mt_b->batch_stats();
    mt_b->experts(es, cb.data(), NC);
    const auto d1 = mt_b->batch_stats();
    const auto p0 = mt_p->batch_stats();
    mt_p->experts(es, cp.data(), NC);
    const auto p1 = mt_p->batch_stats();
    const bool bit = same_bits(yb, yp, size_t(NC) * L * 4);
    CHECK(bit && d1.dispatches - d0.dispatches == 3 && p1.dispatches - p0.dispatches == 3 * NC);
    std::printf("    wide experts H%d L%d (%d calls, edge scales 0/1/240/241/254/255, unaligned x): "
                "batched vs per-call BITWISE %s (%llu / %llu dispatches)\n", H, L, NC, bit ? "yes" : "NO",
                (unsigned long long)(d1.dispatches - d0.dispatches), (unsigned long long)(p1.dispatches - p0.dispatches));
    // grouped tiles 2 / 4 / 8 == batched, bitwise, real geometry
    const std::vector<std::vector<int>> groups = {{2, 2}, {4, 4}, {8, 8}, {1, 3, 8, 17, 2}};
    int gok = 0;
    for (const std::vector<int>& gv : groups) {
        int nc = 0;
        for (int g : gv) nc += g;
        Pages xr(size_t(nc) * L * 4), yr(size_t(nc) * L * 4 * 2);
        std::memcpy(xr.p, x.data(), size_t(nc) * L * 4);
        auto mg = make_backend(BackendKind::Metal, metal_opts());
        auto mb = make_backend(BackendKind::Metal, off);
        for (Pages* pp : {&arena, &xr, &yr}) { mg->register_region(pp->p, pp->n); mb->register_region(pp->p, pp->n); }
        float* yg = reinterpret_cast<float*>(yr.p);
        float* ybb = yg + size_t(nc) * L;
        std::vector<ExpertCall> cg, cbb;
        int c = 0, mgs = 0;
        for (size_t e = 0; e < gv.size(); ++e) {
            const uint8_t* sp = arena.p + (e % 2) * span;
            for (int k = 0; k < gv[e]; ++k, ++c) {
                float* xp = reinterpret_cast<float*>(xr.p) + size_t(c) * L;
                cg.push_back({sp, xp, yg + size_t(c) * L});
                cbb.push_back({sp, xp, ybb + size_t(c) * L});
            }
            mgs = std::max(mgs, gv[e]);
        }
        mg->experts(es, cg.data(), nc);
        mb->experts(es, cbb.data(), nc);
        const bool gsame = same_bits(yg, ybb, size_t(nc) * L * 4);
        CHECK(gsame);
        gok += gsame;
    }
    std::printf("    wide grouped tiles (tile 2/4/8 + mixed {1,3,8,17,2}) vs batched: %d/%zu BITWISE\n", gok, groups.size());
}

// perf-expert-mma round (REPORT-perf-expert-mma.md): routed experts on the tensor units
// (BackendOptions::mma_experts_min, kernels/mxfp4/mxfp4_mma_kernels.metal). Real shape H 4096 x
// L 768, synthetic MXFP4 spans, groups crossing the 16-call tile, repeated tokens across experts.
//   numerics: vs exact double math on the same MXFP4 weights and vs the SIMD kernels (fp16 x and
//             hi + lo x), per scale-byte bucket: every block of w2 row r has scale kS[r % NS]
//             (2 .. 240 = fold path, 241 = s > 240 slow path; 0 = realistic random 112..124), so each
//             bucket's error is measured at its own magnitude (2^-125 .. 2^114 weights). w1 carries
//             realistic scales plus small edge blocks. Not here: scale bytes >= 243 (the outputs
//             overflow f32 on every path), and large w1 scales: a pre-activation beyond ~44 * clamp
//             makes Metal tanh() NaN and ffn_act's max(NaN, 0) = 0 where double / CPU math gives
//             clamp^2 -- pre-existing in the SIMD path (backend_kernels.metal ffn_act), shared by the
//             fused act here, never reached by real routed-expert activations.
//   routing:  the route takes 2 dispatches; tokens < threshold, tokens unknown (0), unaligned x,
//             decode-shaped ops, clamp 0 / > 128 and the default backend (off) are bitwise the SIMD kernels
//   independence: repeat, each call alone, and reversed call order within experts are bitwise
//   model:    synthetic mini model (row tails: N 32 / 64 < 128): chunk 16 == 32 == 96 bitwise, vs the
//             SIMD kernels teacher-forced within the flip envelope
static void test_experts_mma() {
    BackendOptions on = metal_opts(), xo = metal_opts();
    on.mma_experts_min = 16;
    xo.mma_experts_min = 16;
    xo.mma_experts_xs = true;
    auto mon = make_backend(BackendKind::Metal, on), mxs = make_backend(BackendKind::Metal, xo),
         moff = make_backend(BackendKind::Metal, metal_opts());
    CHECK(moff->mma_experts_min() == 0);   // the default: off
    if (mon->mma_experts_min() == 0) {
        std::printf("    SKIP: tensor-unit route unavailable on this device / OS (kernels never routed to)\n");
        return;
    }
    CHECK(mon->mma_experts_min() == 16 && mxs->mma_experts_min() == 16);
    const int H = 4096, L = 768;
    ExpertShape es;
    es.hidden = H; es.latent = L; es.clamp = 16.f; es.tokens = 64;
    es.w1 = 0; es.w1s = uint64_t(H) * L / 2; es.w2 = es.w1s + uint64_t(H) * L / 32;
    es.w2s = es.w2 + uint64_t(L) * H / 2;
    const size_t span = size_t(es.w2s) + size_t(L) * H / 32;
    const std::vector<int> groups = {1, 3, 16, 17, 40, 2};   // calls per expert (tiles of 16: 1,1,1,2,3,1)
    const int NE = int(groups.size()), NT = 64;
    // w2 row r: every block at scale byte kS[r % NS] (0 = realistic random 112..124): per-scale buckets
    static const uint8_t kS[] = {0, 2, 30, 60, 90, 100, 113, 116, 120, 124, 127, 140, 150, 200, 230, 240, 241};
    const int NS = int(sizeof kS);
    Pages arena(span * size_t(NE));
    Rng r(4711);
    for (size_t i = 0; i < arena.n; ++i) arena.p[i] = uint8_t(r.next());
    for (int e = 0; e < NE; ++e) {
        uint8_t* sp = arena.p + size_t(e) * span;
        for (int i = 0; i < H * L / 32; ++i) {
            uint8_t v = uint8_t(116 + r.next() % 9);   // w1: realistic 116..124 + small edge scales
            if (i % 29 == 3) v = 2;
            else if (i % 31 == 5) v = 60;
            else if (i % 37 == 7) v = 100;
            else if (i % 41 == 9) v = 113;
            sp[es.w1s + size_t(i)] = v;
            const int row = i / (H / 32);   // w2: per-row scale buckets
            sp[es.w2s + size_t(i)] = kS[row % NS] ? kS[row % NS] : uint8_t(112 + r.next() % 13);
        }
    }
    // calls: expert-major, ascending tokens of a 64-token chunk (tokens repeat across experts)
    struct C { int e, tok; };
    std::vector<C> cs;
    for (int e = 0; e < NE; ++e) {
        std::vector<int> toks;
        for (int k = 0; k < groups[size_t(e)]; ++k) toks.push_back((e * 11 + k * 7) % NT);
        std::sort(toks.begin(), toks.end());
        toks.erase(std::unique(toks.begin(), toks.end()), toks.end());
        for (int t = 0; toks.size() < size_t(groups[size_t(e)]); ++t)
            if (!std::binary_search(toks.begin(), toks.end(), t)) { toks.push_back(t); std::sort(toks.begin(), toks.end()); }
        for (int t : toks) cs.push_back({e, t});
    }
    const int NC = int(cs.size());
    Pages xp(size_t(NT + 1) * L * 4), yp(size_t(NC) * L * 4 * 8);
    const std::vector<float> xv = Gauss(4712).vec(size_t(NT) * L);
    std::memcpy(xp.p, xv.data(), xv.size() * 4);
    for (Backend* b : {mon.get(), mxs.get(), moff.get()})
        for (Pages* pg : {&arena, &xp, &yp}) b->register_region(pg->p, pg->n);
    float* X = reinterpret_cast<float*>(xp.p);
    auto ys = [&](int set) { return reinterpret_cast<float*>(yp.p) + size_t(set) * size_t(NC) * L; };
    auto calls_of = [&](int set, const float* xbase) {
        std::vector<ExpertCall> v;
        for (int i = 0; i < NC; ++i)
            v.push_back({arena.p + size_t(cs[size_t(i)].e) * span, xbase + size_t(cs[size_t(i)].tok) * L, ys(set) + size_t(i) * L});
        return v;
    };
    auto run = [&](Backend& b, int set, const ExpertShape& s, const float* xbase = nullptr) {
        const std::vector<ExpertCall> v = calls_of(set, xbase ? xbase : X);
        const auto d0 = b.batch_stats();
        b.experts(s, v.data(), NC);
        b.flush();
        return b.batch_stats().dispatches - d0.dispatches;
    };
    const uint64_t d_on = run(*mon, 0, es), d_xs = run(*mxs, 1, es), d_off = run(*moff, 2, es);
    CHECK(d_on == 2 && d_xs == 2 && d_off == 3);
    // per scale bucket (w2 rows r % NS == si) of one call's output: Err vs a reference row set
    auto bucket = [&](const float* a, const float* ref, int si) {
        std::vector<float> av, rv;
        for (int row = si; row < L; row += NS) {
            av.push_back(a[row]);
            rv.push_back(ref[row]);
        }
        return cmp(av, rv);
    };
    // exact double reference for a subset of calls (tile boundaries included)
    double p2[256];
    for (int i = 0; i < 256; ++i) p2[i] = std::ldexp(1.0, i - 127);
    auto wv = [&](const uint8_t* sp, uint64_t wo, uint64_t so, int K, int row, int k) {
        static const double e2m1[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};
        const uint8_t b = sp[wo + uint64_t(row) * uint64_t(K / 2) + uint64_t(k / 2)];
        return e2m1[(k & 1) ? (b >> 4) : (b & 15)] * p2[sp[so + uint64_t(row) * uint64_t(K / 32) + uint64_t(k / 32)]];
    };
    const size_t NSz = static_cast<size_t>(NS);
    std::vector<Err> e_on(NSz), e_xs(NSz), e_off(NSz), b_on(NSz), b_xs(NSz);
    for (int i : {0, 1, 3, 4, 19, 20, 21, 36, 37, 52, 53, 76, NC - 1}) {
        if (i >= NC) continue;
        const uint8_t* sp = arena.p + size_t(cs[size_t(i)].e) * span;
        const float* x = X + size_t(cs[size_t(i)].tok) * L;
        std::vector<double> h(static_cast<size_t>(H));
        for (int row = 0; row < H; ++row) {
            double a = 0;
            for (int k = 0; k < L; ++k) a += wv(sp, es.w1, es.w1s, L, row, k) * double(x[k]);
            const double y = 16.0 * std::tanh(a / 16.0), rr = std::max(y, 0.0);
            h[size_t(row)] = rr * rr;
        }
        std::vector<float> ref(static_cast<size_t>(L));
        for (int row = 0; row < L; ++row) {
            double a = 0;
            for (int k = 0; k < H; ++k) a += wv(sp, es.w2, es.w2s, H, row, k) * h[size_t(k)];
            ref[size_t(row)] = float(a);
        }
        for (int si = 0; si < NS; ++si) {
            e_on[size_t(si)].merge(bucket(ys(0) + size_t(i) * L, ref.data(), si));
            e_xs[size_t(si)].merge(bucket(ys(1) + size_t(i) * L, ref.data(), si));
            e_off[size_t(si)].merge(bucket(ys(2) + size_t(i) * L, ref.data(), si));
        }
    }
    for (int i = 0; i < NC; ++i)
        for (int si = 0; si < NS; ++si) {
            b_on[size_t(si)].merge(bucket(ys(0) + size_t(i) * L, ys(2) + size_t(i) * L, si));
            b_xs[size_t(si)].merge(bucket(ys(1) + size_t(i) * L, ys(2) + size_t(i) * L, si));
        }
    Err w_on, w_xs, w_off, w_bon, w_bxs;   // worst bucket (the SIMD kernels: scale bytes >= 16)
    bool num_ok = true;
    for (int si = 0; si < NS; ++si) {
        const size_t q = size_t(si);
        // scale byte 2: the SIMD kernels' intermediates (~2^-136) are f32 subnormals and flush
        // (~2e-4 off exact); the tensor-unit products stay normal. Real scales are 112..124.
        const bool tiny = kS[si] != 0 && kS[si] < 16;
        const double simd_tol = tiny ? 1e-3 : 1e-5;
        num_ok = num_ok && e_off[q].l2 < simd_tol && e_on[q].l2 < 2e-3 && e_on[q].max_abs < 5e-3 * e_on[q].ref_max &&
                 b_on[q].l2 < 2e-3 && e_xs[q].l2 < 1e-5 && e_xs[q].max_abs < 2e-5 * e_xs[q].ref_max && b_xs[q].l2 < simd_tol;
        if (!tiny) w_off.merge(e_off[q]), w_bxs.merge(b_xs[q]);
        w_on.merge(e_on[q]);
        w_xs.merge(e_xs[q]);
        w_bon.merge(b_on[q]);
    }
    CHECK(num_ok);
    std::printf("    experts H%d L%d, %d calls in groups {1,3,16,17,40,2}: dispatches mma %llu / xs %llu / simd %llu\n"
                "      vs exact, %d w2 scale buckets 2..241 + realistic (13 calls; worst rel-L2): mma %.2e, xs %.2e, simd %.2e "
                "(scale 2: %.2e, subnormal flush)\n      vs simd (all calls, worst bucket rel-L2): mma %.2e, xs %.2e (scale >= 16); "
                "rel-L2 by scale byte (mma / xs vs exact):",
                H, L, NC, (unsigned long long)d_on, (unsigned long long)d_xs, (unsigned long long)d_off, NS, w_on.l2, w_xs.l2, w_off.l2,
                e_off[1].l2, w_bon.l2, w_bxs.l2);
    for (int si = 0; si < NS; ++si)
        std::printf("%s%s%d %.1e/%.1e", si % 6 == 0 ? "\n       " : "", " ", int(kS[si]), e_on[size_t(si)].l2, e_xs[size_t(si)].l2);
    std::printf("   (0 = realistic 112..124)\n");
    // independence: repeat; every call alone in its own op; reversed call order within each expert
    run(*mon, 3, es);
    const bool rep = same_bits(ys(3), ys(0), size_t(NC) * L * 4);
    bool alone = true;
    {
        const std::vector<ExpertCall> v = calls_of(4, X);
        for (int i = 0; i < NC; ++i) mon->experts(es, &v[size_t(i)], 1);
        mon->flush();
        alone = same_bits(ys(4), ys(0), size_t(NC) * L * 4);
    }
    bool rev = true;
    {
        std::vector<ExpertCall> v = calls_of(5, X);
        std::vector<ExpertCall> rv;
        for (int e = 0, c0 = 0; e < NE; c0 += groups[size_t(e)], ++e)
            for (int k = groups[size_t(e)] - 1; k >= 0; --k) rv.push_back(v[size_t(c0 + k)]);
        mon->experts(es, rv.data(), NC);
        mon->flush();
        rev = same_bits(ys(5), ys(0), size_t(NC) * L * 4);
    }
    CHECK(rep && alone && rev);
    // routing: below the threshold / unknown tokens / unaligned x / decode-shaped -> bitwise the SIMD kernels
    ExpertShape e15 = es, e0 = es;
    e15.tokens = 15;
    e0.tokens = 0;
    run(*mon, 3, e15);
    run(*mon, 4, e0);
    const bool below = same_bits(ys(3), ys(2), size_t(NC) * L * 4) && same_bits(ys(4), ys(2), size_t(NC) * L * 4);
    float* Xu = X + 1;   // 4-byte aligned, not 16: the route needs 16-byte x rows
    const uint64_t du = run(*mon, 5, es, Xu);
    run(*moff, 6, es, Xu);
    const bool unal = du == 3 && same_bits(ys(5), ys(6), size_t(NC) * L * 4);
    bool dec = true;
    {
        std::vector<ExpertCall> v;
        for (int e = 0; e < NE; ++e) v.push_back({arena.p + size_t(e) * span, X + size_t(e) * L, ys(7) + size_t(e) * L});
        std::vector<ExpertCall> w = v;
        for (int e = 0; e < NE; ++e) w[size_t(e)].y = ys(6) + size_t(e) * L;
        ExpertShape e1 = es;
        e1.tokens = 1;
        mon->experts(e1, v.data(), NE);
        moff->experts(e1, w.data(), NE);
        mon->flush();
        moff->flush();
        dec = same_bits(ys(7), ys(6), size_t(NE) * L * 4);
    }
    // unclamped (0) / wide (200) activations: relu^2 could leave fp16 on the w2 input -> SIMD kernels
    bool clamp_ok = true;
    for (const float cl : {0.f, 200.f}) {
        ExpertShape ec = es;
        ec.clamp = cl;
        const uint64_t dc = run(*mon, 3, ec);
        run(*moff, 6, ec);
        clamp_ok = clamp_ok && dc == 3 && same_bits(ys(3), ys(6), size_t(NC) * L * 4);
    }
    CHECK(below && unal && dec && clamp_ok);
    std::printf("    mma: repeat %s, each call alone %s, reversed call order %s (bitwise); tokens 15 / 0, unaligned x, decode-shaped, "
                "clamp 0 / 200 -> simd kernels bitwise %s\n",
                rep ? "yes" : "NO", alone ? "yes" : "NO", rev ? "yes" : "NO", below && unal && dec && clamp_ok ? "yes" : "NO");
    // model: chunk invariance + envelope vs the SIMD kernels (decode steps are n = 1: the SIMD kernels)
    {
        const std::string dir = dir_of("model");
        WeightStore ws(dir);
        const ModelParams p = ModelParams::load(dir + "/params.json");
        const int V = p.vocab_size, STEPS = 8;
        const std::vector<int32_t> prompt = make_prompt(96, 616, V);
        auto q = [](EngineConfig c, int mn, bool xs = false) {
            c.backend_opts.mma_experts_min = mn;
            c.backend_opts.mma_experts_xs = xs;
            return c;
        };
        NemoModel m16(ws, dir, p, q(cfg_of(BackendKind::Metal, 16), 16)), m32(ws, dir, p, q(cfg_of(BackendKind::Metal, 32), 16));
        NemoModel m96(ws, dir, p, q(cfg_of(BackendKind::Metal, 96), 16)), moffm(ws, dir, p, q(cfg_of(BackendKind::Metal, 64), 0));
        NemoModel mx(ws, dir, p, q(cfg_of(BackendKind::Metal, 64), 16, true));
        const Trace t_off = run_trace(moffm, 0, prompt, STEPS);
        const Trace t16 = run_trace(m16, 0, prompt, STEPS, &t_off.tokens), t32 = run_trace(m32, 0, prompt, STEPS, &t_off.tokens),
                    t96 = run_trace(m96, 0, prompt, STEPS, &t_off.tokens), tx = run_trace(mx, 0, prompt, STEPS, &t_off.tokens);
        const bool chunk_inv = t16.logits == t32.logits && t16.logits == t96.logits;
        const bool taken = t96.logits[0] != t_off.logits[0];
        Err e, ex;
        int agree = 0, agree_x = 0;
        for (size_t i = 0; i < t_off.logits.size(); ++i) {
            e.merge(cmp(t96.logits[i], t_off.logits[i]));
            ex.merge(cmp(tx.logits[i], t_off.logits[i]));
            agree += argmax(t96.logits[i].data(), V) == argmax(t_off.logits[i].data(), V);
            agree_x += argmax(tx.logits[i].data(), V) == argmax(t_off.logits[i].data(), V);
        }
        CHECK(chunk_inv && taken && e.max_rel < kFlipElem && e.l2 < kFlipL2 && ex.max_rel < kFlipElem && ex.l2 < kFlipL2);
        std::printf("    model (96-tok prompt + %d decode): mma experts chunk 16 == 32 == 96 logits bitwise %s (route taken %s); vs "
                    "simd kernels (teacher-forced): max rel %.2e rel-L2 %.2e (envelope %.2f / %.0e), argmax %d/%zu;\n      with "
                    "--mma-experts-xs: max rel %.2e rel-L2 %.2e, argmax %d/%zu\n",
                    STEPS, chunk_inv ? "yes" : "NO", taken ? "yes" : "NO", e.max_rel, e.l2, kFlipElem, kFlipL2, agree,
                    t_off.logits.size(), ex.max_rel, ex.l2, agree_x, t_off.logits.size());
    }
}



// =====================================================================================
// vision round (REPORT-vision.md): the encoder's ops, region lifetime, the tower and an
// image prefill on Metal vs CPU, ImageIO decoding, and real-dims kernel timings on
// synthetic tensors (<= ~60 MB). No real weights.
// =====================================================================================
static void test_vision_ops() {
    auto cpu = make_cpu_backend();
    auto mtl = make_backend(BackendKind::Metal, metal_opts());
    Gauss G(41);
    // rope_pairs: contract(off) kernel == ref::rope_pairs bitwise (q + k, and q alone)
    {
        const int n = 7, heads = 3, hd = 16;
        const std::vector<float> q = G.vec(size_t(n * heads * hd)), k = G.vec(q.size()), cs0 = G.vec(size_t(n * hd));
        std::vector<float> cs(cs0.size());
        for (size_t i = 0; i < cs.size(); i += 2) {   // unit (cos, sin) pairs
            cs[i] = std::cos(cs0[i]);
            cs[i + 1] = std::sin(cs0[i]);
        }
        std::vector<float> qc = q, kc = k, qm = q, km = k, q1 = q;
        cpu->rope_pairs(n, heads, hd, cs.data(), qc.data(), kc.data());
        mtl->rope_pairs(n, heads, hd, cs.data(), qm.data(), km.data());
        mtl->rope_pairs(n, heads, hd, cs.data(), q1.data(), nullptr);
        CHECK(same_bits(qm.data(), qc.data(), q.size() * 4) && same_bits(km.data(), kc.data(), k.size() * 4) &&
              same_bits(q1.data(), qc.data(), q.size() * 4));
    }
    // attention: every compiled head dim, tails (n % 32 != 0), nq != nk, n = 1, sharp softmax
    struct Case { int nq, nk, heads, hd; float qs; };
    const Case cases[] = {{17, 17, 3, 8, 1.f}, {1, 1, 2, 16, 1.f}, {33, 33, 2, 32, 1.f}, {40, 70, 2, 64, 1.f},
                          {100, 100, 1, 128, 1.f}, {64, 64, 4, 128, 6.f}, {5, 129, 2, 16, 8.f}, {31, 31, 2, 24, 1.f}};
    double worst = 0;
    for (const Case& c : cases) {
        const size_t ld = size_t(c.heads * c.hd);
        const std::vector<float> q = G.vec(size_t(c.nq) * ld, c.qs), k = G.vec(size_t(c.nk) * ld, c.qs), v = G.vec(size_t(c.nk) * ld);
        std::vector<float> oc(size_t(c.nq) * ld), om(oc.size(), 7.f);
        const float scale = 1.f / std::sqrt(float(c.hd));
        cpu->attention(c.nq, c.nk, c.heads, c.hd, scale, q.data(), k.data(), v.data(), oc.data());
        mtl->attention(c.nq, c.nk, c.heads, c.hd, scale, q.data(), k.data(), v.data(), om.data());
        const Err e = cmp(om, oc);
        if (c.hd == 24) CHECK(same_bits(om.data(), oc.data(), oc.size() * 4));   // no kernel: the reference
        else worst = std::max(worst, e.max_rel);
        std::printf("      attention nq %3d nk %3d heads %d hd %3d q-scale %.0f: max rel %.2e rel-L2 %.2e max abs %.2e\n", c.nq, c.nk,
                    c.heads, c.hd, double(c.qs), e.max_rel, e.l2, e.max_abs);
        // Sharp softmax (q-scale 6: scores ~36 sigma) is ill-conditioned: the f32 rounding of a
        // score (the CPU reference rounds it too, in another order) moves its weight by ~2e-5,
        // so elementwise error grows while rel-L2 stays ~1e-6.
        CHECK(e.l2 < 1e-5 && e.max_rel < (c.qs > 1.f ? 2e-3 : 1e-4));
    }
    // silu_mul (aliasing out == g), gelu_tanh
    {
        const size_t N = 5000;
        const std::vector<float> g = G.vec(N, 6.f), u = G.vec(N);
        std::vector<float> oc(N), gm = g, gc(N), xm = g;
        cpu->silu_mul(N, g.data(), u.data(), oc.data());
        mtl->silu_mul(N, gm.data(), u.data(), gm.data());
        cpu->gelu_tanh(N, (gc = g).data());
        mtl->gelu_tanh(N, xm.data());
        const Err es = cmp(gm, oc), eg = cmp(xm, gc);
        CHECK(es.max_rel < 1e-5 && eg.max_rel < 1e-5);
        std::printf("    rope_pairs BITWISE; attention hd 8/16/32/64/128 (tails, nq != nk, n = 1, sharp) max rel %.1e, hd 24 -> reference;\n"
                    "    silu_mul (in place) %.1e (%zu/%zu bits differ), gelu_tanh %.1e\n",
                    worst, es.max_rel, bits_differ(gm.data(), oc.data(), N), N, eg.max_rel);
    }
}

static void test_vision_regions() {
    auto mtl = make_backend(BackendKind::Metal, metal_opts());
    const size_t pg = 16384;
    Pages A(4 * pg), C(8 * pg);
    float* a = reinterpret_cast<float*>(A.p);
    const size_t n = 1024;
    for (size_t i = 0; i < 2 * n; ++i) a[i] = float(i);
    mtl->set_deferred(true);
    // queued (no commit) iff the output is bound in place
    auto in_place = [&](float* x, float* y, float* out) {
        const uint64_t c0 = mtl->batch_stats().command_buffers;
        std::fill(out, out + n, -1.f);
        mtl->add(n, x, y, out);
        const bool queued = mtl->batch_stats().command_buffers == c0;
        mtl->flush();
        bool ok = true;
        for (size_t i = 0; i < n; ++i) ok &= out[i] == x[i] + y[i];
        CHECK(ok);
        return queued;
    };
    float* out = a + 2 * n;
    CHECK(!in_place(a, a + n, out));                     // unregistered: staged, the op flushes
    mtl->register_region(A.p, A.n);
    CHECK(in_place(a, a + n, out));
    mtl->register_region(A.p + pg, pg);                  // covered: absorbed (no new buffer)
    mtl->unregister_region(A.p + pg, pg);                // ... and its unregister is a no-op
    CHECK(in_place(a, a + n, out));
    mtl->register_region(A.p, A.n);                      // same range twice: nests
    mtl->unregister_region(A.p, A.n);
    CHECK(in_place(a, a + n, out));
    mtl->unregister_region(A.p, A.n);                    // last reference: gone (staged again)
    CHECK(!in_place(a, a + n, out));
    // a region registered INSIDE a later, larger one: pointers past the inner one still bind
    // through the outer region (resolve_region's outer list)
    float* c = reinterpret_cast<float*>(C.p + 5 * pg);
    for (size_t i = 0; i < 2 * n; ++i) c[i] = float(i % 97);
    mtl->register_region(C.p + 2 * pg, pg);
    mtl->register_region(C.p, C.n);
    CHECK(in_place(c, c + n, c + 2 * n));
    mtl->unregister_region(C.p + 2 * pg, pg);
    CHECK(in_place(c, c + n, c + 2 * n));
    mtl->unregister_region(C.p, C.n);
    CHECK(!in_place(c, c + n, c + 2 * n));
    std::printf("    register / covered / nested / unregister: in-place binding exactly while registered; outer-region lookup\n");
}

static void test_vision_model() {
    const std::string dir = dir_of("model_vis");
    WeightStore ws(dir);
    const VisionParams p = VisionParams::load(dir + "/params.json");
    auto cpu = make_cpu_backend();
    auto mtl = make_backend(BackendKind::Metal, metal_opts());
    VisionModel vc(ws, p);
    VisionModel::Options of;
    of.tensor_units = false;
    VisionModel vm(ws, p), vf(ws, p, of);
    vm.attach(*mtl);
    Gauss G(57);
    double wm = 0, wf = 0;
    bool det = true;
    for (auto [rows, cols] : {std::pair<int, int>{2, 2}, {4, 4}, {6, 4}, {8, 10}}) {
        const std::vector<float> patches = G.vec(size_t(rows * cols * 588), 0.8f);
        const size_t nt = size_t(rows / 2) * size_t(cols / 2) * size_t(p.text_dim);
        std::vector<float> oc(nt), om(nt), of2(nt), od(nt);
        vc.encode(*cpu, patches.data(), rows, cols, oc.data());
        vm.encode(*mtl, patches.data(), rows, cols, om.data());
        vf.encode(*mtl, patches.data(), rows, cols, of2.data());   // weights not registered: staged per op
        mtl->set_deferred(true);                                   // as inside NemoModel
        vm.encode(*mtl, patches.data(), rows, cols, od.data());
        mtl->set_deferred(false);
        det &= same_bits(od.data(), om.data(), nt * 4);
        wm = std::max(wm, cmp(om, oc).max_rel);
        wf = std::max(wf, cmp(of2, oc).max_rel);
    }
    CHECK(det && wm < 1e-4 && wf < 1e-4);
    vm.detach(*mtl);
    std::printf("    tower Metal vs CPU, grids 2x2..8x10 (4..80 patches): tensor-unit route max rel %.1e, f32 tiled route %.1e;\n"
                "    deferred == synchronous BITWISE: %s (mma route %s)\n",
                wm, wf, det ? "yes" : "NO", mtl->mma_dense_min() > 0 ? "available" : "unavailable");

    // NemoModel: encode_image + [IMG] overrides, Metal vs CPU, then release
    const ModelParams mp = ModelParams::load(dir + "/params.json");
    NemoModel mm(ws, dir, mp, cfg_of(BackendKind::Metal, 64)), mc(ws, dir, mp, cfg_of(BackendKind::Cpu, 64));
    const int rows = 4, cols = 6, wt = cols / 2, ht = rows / 2, D = mp.dim, V = mm.vocab();
    const std::vector<float> patches = G.vec(size_t(rows * cols * 588), 0.8f);
    std::vector<float> fm(size_t(wt * ht * D)), fc(fm.size());
    mm.encode_image(patches.data(), rows, cols, fm.data());
    mc.encode_image(patches.data(), rows, cols, fc.data());
    const Err ef = cmp(fm, fc);
    CHECK(ef.max_rel < 1e-4 && mm.vision_info().loaded && mm.vision_info().resident_bytes > 0);
    std::vector<int32_t> ids = make_prompt(6, 8, V);
    size_t off = ids.size();
    for (int y = 0; y < ht; ++y) {
        for (int x = 0; x < wt; ++x) ids.push_back(10);
        ids.push_back(y + 1 < ht ? 12 : 13);
    }
    for (int32_t t : make_prompt(5, 9, V)) ids.push_back(t);
    std::vector<const float*> em(ids.size(), nullptr), ec(ids.size(), nullptr);
    for (int y = 0; y < ht; ++y)
        for (int x = 0; x < wt; ++x) {
            em[off + size_t(y * (wt + 1) + x)] = fm.data() + size_t(y * wt + x) * size_t(D);
            ec[off + size_t(y * (wt + 1) + x)] = fc.data() + size_t(y * wt + x) * size_t(D);
        }
    // (a) the SAME image rows on both backends: the override path itself, within the text model's
    //     end-to-end tolerance; (b) each backend's own rows (features differ ~1e-5): the model's
    //     bf16 / e4m3 quantizers may flip one rounding -> the flip envelope (see the file header).
    // Cross-backend logits of these short prompts sit in the synthetic model's flip envelope
    // even WITHOUT an image (control: the same ids, plain token embeddings), so: (1) the override
    // path on Metal is checked exactly (own embedding rows == plain, bitwise), (2) Metal vs CPU
    // with the SAME image rows and with each backend's OWN rows stay in the envelope.
    const std::vector<float> pm = mm.prefill(ids, 1), pc = mc.prefill(ids, 1);
    const Err ep = cmp(pm, pc);
    mm.reset(1);
    {
        const TensorMeta* te = ws.tensor("tok_embeddings.weight");
        std::vector<std::vector<float>> rws;
        std::vector<const float*> own;
        for (int32_t t : ids) rws.push_back(ref::to_f32(ws.data(*te) + size_t(t) * size_t(D) * 2, size_t(D), "BF16"));
        for (const auto& r : rws) own.push_back(r.data());
        CHECK(same_bits(mm.prefill(ids, 1, own).data(), pm.data(), size_t(V) * 4));
        mm.reset(1);
    }
    const std::vector<float> ls = mm.prefill(ids, 0, ec), lc = mc.prefill(ids, 0, ec);
    const Err es = cmp(ls, lc);
    CHECK(es.max_rel < kFlipElem && es.l2 < kFlipL2 && argmax(ls.data(), V) == argmax(lc.data(), V));
    mm.reset(0);
    const std::vector<float> lm = mm.prefill(ids, 0, em);
    const Err el = cmp(lm, lc);
    CHECK(el.max_rel < kFlipElem && el.l2 < kFlipL2 && argmax(lm.data(), V) == argmax(lc.data(), V));
    // after release the model is the text model again: a text prefill == a fresh Metal model's
    mm.release_vision();
    CHECK(!mm.vision_info().loaded);
    const std::vector<int32_t> tp = make_prompt(9, 10, V);
    const std::vector<float> after = mm.prefill(tp, 1);
    NemoModel fresh(ws, dir, mp, cfg_of(BackendKind::Metal, 64));
    CHECK(same_bits(fresh.prefill(tp, 1).data(), after.data(), size_t(V) * 4));
    std::printf("    NemoModel encode_image Metal vs CPU max rel %.1e; Metal own-row overrides == plain BITWISE; image prefill (%zu ids,\n"
                "    %d [IMG]) Metal vs CPU logits: same rows %.1e / %.1e, own rows %.1e / %.1e (max rel / rel-L2; control: the same ids\n"
                "    without the image %.1e / %.1e; envelope %.2f / %.0e), argmax equal; after release_vision a text prefill == a fresh\n"
                "    Metal model BITWISE\n",
                ef.max_rel, ids.size(), wt * ht, es.max_rel, es.l2, el.max_rel, el.l2, ep.max_rel, ep.l2, kFlipElem, kFlipL2);
}

static void test_vision_decode() {
    // ImageIO round trip: straight-alpha RGBA PNG -> decode_file == rgba_over_white (raw path)
    const int w = 37, h = 23;
    std::vector<uint8_t> rgba(size_t(w * h * 4));
    Rng r(12);
    for (uint8_t& b : rgba) b = uint8_t(r.next());
    for (int i = 0; i < 40; ++i) rgba[size_t(4 * i + 3)] = i % 2 ? 0 : 255;   // fully transparent / opaque pixels too
    const std::string path = g_dir + "/vision_rgba.png";
    CHECK(image::write_png_rgba(path, rgba.data(), w, h));
    const image::Rgb8 got = image::decode_file(path);
    const image::Rgb8 want = image::rgba_over_white(rgba.data(), w, h);
    CHECK(got.width == w && got.height == h && got.px == want.px);
    for (size_t i = 0; i < rgba.size(); i += 4) rgba[i + 3] = 255;      // opaque: RGB passes through
    CHECK(image::write_png_rgba(path, rgba.data(), w, h));
    const image::Rgb8 op = image::decode_file(path);
    bool same = op.px.size() == size_t(w * h * 3);
    for (size_t i = 0; same && i < size_t(w * h); ++i)
        for (size_t c = 0; c < 3; ++c) same &= op.px[3 * i + c] == rgba[4 * i + c];
    CHECK(same);
    bool threw = false;
    try {
        image::decode_file(g_dir + "/model_vis/params.json");
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
    std::printf("    PNG (straight alpha, 0 / 255 / random) -> ImageIO raw path == PIL paste-over-white BITWISE; opaque == RGB; non-image throws\n");
}

static void test_vision_timing() {
    // Real tower dims on synthetic tensors (no checkpoint): one attention head pair at the max
    // image (1540x1540 -> 110x110 = 12100 patches) and the BF16 projections at 1024 tokens.
    auto mtl = make_backend(BackendKind::Metal, metal_opts());
    auto cpu = make_cpu_backend();
    Gauss G(99);
    auto time_ms = [&](const std::function<void()>& f, int reps) {
        f();   // warm (pipeline, residency)
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) f();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
    };
    const int hd = 128, heads = 2;
    double att_ms[2] = {0, 0};
    const int ns[2] = {12100, 4096};
    for (int k = 0; k < 2; ++k) {
        const int n = ns[k];
        const size_t ld = size_t(heads * hd), bytes = size_t(n) * ld * 4;
        Pages q(bytes), kk(bytes), v(bytes), o(bytes);
        for (Pages* pp : {&q, &kk, &v}) {
            const std::vector<float> x = G.vec(size_t(n) * ld);
            std::memcpy(pp->p, x.data(), bytes);
        }
        for (Pages* pp : {&q, &kk, &v, &o}) mtl->register_region(pp->p, pp->n);
        const float* qf = reinterpret_cast<const float*>(q.p);
        float* of = reinterpret_cast<float*>(o.p);
        att_ms[k] = time_ms([&] { mtl->attention(n, n, heads, hd, 0.0883883f, qf, reinterpret_cast<const float*>(kk.p),
                                                 reinterpret_cast<const float*>(v.p), of); }, k == 0 ? 2 : 4);
        // spot-check 8 query rows against the reference (full key range)
        std::vector<float> ref(8 * ld);
        const int q0 = n / 3;
        cpu->attention(8, n, heads, hd, 0.0883883f, qf + size_t(q0) * ld, reinterpret_cast<const float*>(kk.p),
                       reinterpret_cast<const float*>(v.p), ref.data());
        const Err es = cmp(of + size_t(q0) * ld, ref.data(), ref.size());
        std::printf("      spot rows n=%d: max rel %.2e rel-L2 %.2e max abs %.2e (ref max %.2e)\n", n, es.max_rel, es.l2, es.max_abs, es.ref_max);
        CHECK(es.l2 < 1e-5 && es.max_rel < 1e-3);   // f32 online softmax over 12100 keys vs f64 sums
        for (Pages* pp : {&q, &kk, &v, &o}) mtl->unregister_region(pp->p, pp->n);
    }
    // projections: 2048x2048 (q/k/v/o) and 6144x2048 (w1/w3; w2 is its transpose) at n = 1024
    const int n = 1024;
    double mm_ms[2][2] = {{0, 0}, {0, 0}};
    const int shapes[2][2] = {{2048, 2048}, {6144, 2048}};
    for (int s = 0; s < 2; ++s) {
        const int R = shapes[s][0], Cc = shapes[s][1];
        Pages W(size_t(R) * Cc * 2), X(size_t(n) * Cc * 4), Y(size_t(n) * R * 4);
        for (size_t i = 0; i < size_t(R) * Cc; ++i) {
            const uint16_t hbits = ref::f32_to_bf16(G() * 0.02f);
            std::memcpy(W.p + 2 * i, &hbits, 2);
        }
        const std::vector<float> x = G.vec(size_t(n) * Cc);
        std::memcpy(X.p, x.data(), x.size() * 4);
        for (Pages* pp : {&W, &X, &Y}) mtl->register_region(pp->p, pp->n);
        for (int wide = 0; wide < 2; ++wide) {
            ref::DenseW dw;
            dw.p = W.p;
            dw.dt = ref::WDType::BF16;
            dw.rows = R;
            dw.cols = Cc;
            dw.wide = wide == 1;
            mm_ms[s][wide] = time_ms([&] { mtl->matmul(dw, reinterpret_cast<const float*>(X.p), n, reinterpret_cast<float*>(Y.p)); }, 3);
        }
        for (Pages* pp : {&W, &X, &Y}) mtl->unregister_region(pp->p, pp->n);
    }
    // per-layer estimate at N patches: 4 x (2048^2) + 3 x (6144x2048) projections (linear in N) + attention (16 heads, ~N^2)
    auto layer_ms = [&](int N, int wide, double att2) {
        return (4 * mm_ms[0][wide] + 3 * mm_ms[1][wide]) * double(N) / n + att2 * 8.0;
    };
    std::printf("    attention (2 heads x 128) n=12100: %.1f ms, n=4096: %.1f ms (spot rows vs reference ok)\n"
                "    BF16 projections n=1024: 2048x2048 %.2f ms (f32 tiled) / %.2f ms (wide: %s); 6144x2048 %.2f / %.2f ms\n"
                "    => estimated 30-layer tower: 12100 patches (1540x1540) %.1f s tensor-unit / %.1f s tiled; 4096 patches %.1f s / %.1f s\n",
                att_ms[0], att_ms[1], mm_ms[0][0], mm_ms[0][1], mtl->mma_dense_min() > 0 ? "tensor units" : "wide f32",
                mm_ms[1][0], mm_ms[1][1], 30 * layer_ms(12100, 1, att_ms[0]) / 1e3, 30 * layer_ms(12100, 0, att_ms[0]) / 1e3,
                30 * layer_ms(4096, 1, att_ms[1]) / 1e3, 30 * layer_ms(4096, 0, att_ms[1]) / 1e3);
}

// perf-arena-automax: the device limits the guards use, the in-place binding check the model
// uses to refuse an arena Metal cannot wrap, and the extended budget path on the Metal model
// (prefill staging counted, no MTP caches when off). Small allocations only (a few pages).
static void test_arena_limits() {
    auto mtl = make_backend(BackendKind::Metal, metal_opts());
    const Backend::MemLimits lim = mtl->mem_limits();
    std::printf("    maxBufferLength %.2f GiB, recommendedMaxWorkingSetSize %.2f GiB\n", double(lim.max_buffer) / double(1ull << 30),
                double(lim.recommended_working_set) / double(1ull << 30));
    CHECK(lim.max_buffer > 0 && lim.recommended_working_set > 0);
    CHECK(make_cpu_backend()->mem_limits().max_buffer == 0);
    const size_t pg = 16384, n = 4 * pg;
    void* p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    CHECK(p != MAP_FAILED);
    if (p == MAP_FAILED) return;
    CHECK(!mtl->bound_in_place(p, n));                         // not registered yet
    mtl->register_region(p, n);
    CHECK(mtl->bound_in_place(p, n));
    CHECK(mtl->bound_in_place(static_cast<uint8_t*>(p) + pg, pg));   // inside the region
    CHECK(mtl->unbound_regions().count == 0);
    mtl->register_region(static_cast<uint8_t*>(p) + 64, 128);  // not page aligned: staged, not "unbound"
    CHECK(mtl->unbound_regions().count == 0);
    mtl->unregister_region(p, n);
    CHECK(!mtl->bound_in_place(p, n));
    CHECK(make_cpu_backend()->bound_in_place(p, n));            // CPU binds nothing: always "in place"
    munmap(p, n);
    // the model on Metal: arena bound in place; extended path counts the prefill staging
    const std::string dir = dir_of("model");
    WeightStore ws(dir);
    const ModelParams pp = ModelParams::load(dir + "/params.json");
    EngineConfig mc = cfg_of(BackendKind::Metal, 8);
    NemoModel legacy(ws, dir, pp, mc);
    CHECK(legacy.backend().bound_in_place(legacy.arena().base(), size_t(legacy.arena().capacity_bytes())));
    // perf2-budget-exact: every path counts the same staging bound and the GPU dense set
    CHECK(!legacy.arena_budget_info().extended && legacy.arena_budget_info().policy == "manual");
    CHECK(legacy.arena_budget_info().staging_bytes == prefill_staging_bytes(legacy.staging_shape()));
    CHECK(legacy.arena_budget_info().dense_bytes == legacy.gpu_dense_bytes() && legacy.gpu_dense_bytes() > 0);
    const uint64_t planned = legacy.arena_budget_info().planned_bytes;
    EngineConfig ec = mc;
    ec.arena_auto_max = true;
    ec.memory_reserve_bytes = 0;
    ec.mtp_caches = false;
    ec.memory_target_gb = double(planned + (2ull << 30) + (1ull << 29)) / double(1ull << 30);   // -> 2 GiB request
    NemoModel ext(ws, dir, pp, ec);
    const ArenaBudgetInfo& bi = ext.arena_budget_info();
    CHECK(bi.extended && bi.policy == "auto-max" && bi.requested_bytes == (2ull << 30));
    CHECK(bi.staging_bytes == prefill_staging_bytes(ext.staging_shape()));
    CHECK(ext.staging_shape().chunk == 8 && ext.staging_shape().ctx == 256);
    CHECK(bi.mtp_bytes == 0 && !ext.has_mtp_caches());
    CHECK(ext.backend().bound_in_place(ext.arena().base(), size_t(ext.arena().capacity_bytes())));
    CHECK(ext.gpu_dense_bytes() > 0);
    const std::vector<float>& lg = ext.prefill(make_prompt(3, 20, pp.vocab_size), 0);
    CHECK(lg.size() == size_t(pp.vocab_size));
    const Backend::StagingInfo st = ext.backend().staging_info();
    CHECK(st.peak >= st.bytes);
}

// perf2-budget-exact: Metal scratch actually held by prefill forwards (Backend::scratch_stats) vs
// prefill_staging_bound(model.staging_shape()), term by term, on the synthetic model. Shapes: chunk
// 16 / 64 (MMA dense + MMA experts routes) and a 1 row-per-pass DSA scores cap (8 KiB) so the
// indexer runs its row passes; a multi-chunk prefill, a decode step and an eval-style forward
// with every row's logits read out (the readout term). (The "auto" resolution at load is checked
// on CPU in test_serve arena_automax: its 8 GiB floor is too big an arena to bind on Metal here.)
static void test_staging_bound() {
    const std::string dir = dir_of("model");
    WeightStore ws(dir);
    const ModelParams pp = ModelParams::load(dir + "/params.json");
    const int V = pp.vocab_size;
    struct Shape { int chunk; uint64_t cap; int64_t ctx; int prompt; int block = 0; };
    // the last shape grows the private scores buffer past its 1 MiB minimum (64 rows x 5,000 keys)
    for (const Shape& z : {Shape{16, uint64_t(64) << 20, 1024, 700}, Shape{16, uint64_t(8) << 10, 1024, 700},
                           Shape{64, uint64_t(64) << 20, 1024, 700}, Shape{64, uint64_t(8) << 10, 1024, 700},
                           Shape{64, uint64_t(64) << 20, 8192, 5000},
                           // block prefill: 700 = one stretched block; 5000 = 2 x 2048 + 904
                           Shape{64, uint64_t(64) << 20, 1024, 700, 512}, Shape{64, uint64_t(64) << 20, 8192, 5000, 2048}}) {
        {
            const int chunk = z.chunk;
            const uint64_t cap = z.cap;
            EngineConfig c = cfg_of(BackendKind::Metal, chunk);
            c.n_slots = 1;
            c.capacity = z.ctx;
            c.backend_opts.dsa_scores_bytes = cap;
            c.prefill_block = z.block;
            NemoModel m(ws, dir, pp, c);
            const StagingShape sh = m.staging_shape();
            const StagingBound b = prefill_staging_bound(sh);
            CHECK(sh.chunk == chunk && sh.ctx == z.ctx && sh.vocab == V && sh.n_gdp == m.schedule().n_gdp &&
                  sh.n_moe == m.schedule().n_moe && sh.dsa_scores_cap == cap);
            CHECK(m.arena_budget_info().staging_bytes == b.total);
            m.prefill(make_prompt(z.prompt, 90 + uint64_t(chunk), V), 0);   // 11..79 chunks
            m.decode_step(0, 1234);
            std::vector<float> lg;
            m.reset(0);
            m.forward(make_prompt(chunk, 91, V).data(), chunk, 0, &lg, nullptr);   // eval: all rows read out
            CHECK(lg.size() == size_t(chunk) * size_t(V));
            const Backend::ScratchStats ss = m.backend().scratch_stats();
            if (z.prompt > 4096) CHECK(ss.dsa_scores > (size_t(1) << 20));   // grown: the 1.5x transient term is live
            std::printf("    chunk %d ctx %lld scores cap %llu KiB: staged demand %.2f / D+readout %.2f MiB (req max %.2f / readout %.2f), "
                        "stage peak %.2f / %.2f MiB; private gdp %.2f/%.2f experts %.2f/%.2f scores %.2f/%.2f topk %.2f/%.2f "
                        "mqa %.2f/%.2f mma %.2f/%.2f MiB; total bound %.1f MiB\n",
                        chunk, (long long)z.ctx, (unsigned long long)(cap >> 10), ss.stage_demand_peak / 1048576.0,
                        (b.shared_demand + b.readout) / 1048576.0, ss.stage_req_max / 1048576.0, b.readout / 1048576.0,
                        ss.stage_peak / 1048576.0, b.shared / 1048576.0, ss.gdp_scratch / 1048576.0, b.gdp / 1048576.0,
                        ss.expert_h / 1048576.0, b.experts / 1048576.0, ss.dsa_scores / 1048576.0, b.dsa_scores / 1048576.0,
                        ss.dsa_topk / 1048576.0, b.dsa_topk / 1048576.0, ss.mqa_part / 1048576.0, b.mqa / 1048576.0,
                        ss.mma_part / 1048576.0, b.mma / 1048576.0, b.total / 1048576.0);
            CHECK(ss.stage_demand_peak <= b.shared_demand + b.readout);   // per-forward staged bytes
            CHECK(ss.stage_req_max <= std::max(b.shared_demand, b.readout));
            CHECK(ss.stage_peak <= b.shared);                             // buffers held, incl. retired
            CHECK(ss.gdp_scratch > 0 && ss.gdp_scratch <= b.gdp);          // the planes really moved off staging
            CHECK(ss.expert_h > 0 && ss.expert_h <= b.experts);
            CHECK(ss.dsa_scores > 0 && ss.dsa_scores <= b.dsa_scores);
            CHECK(ss.dsa_topk <= b.dsa_topk && ss.mqa_part <= b.mqa && ss.mma_part <= b.mma);
            // the measured total stays under the planned term the clamp subtracts
            CHECK(uint64_t(ss.stage_peak) + ss.gdp_scratch + ss.expert_h + ss.dsa_scores + ss.dsa_topk + ss.mqa_part +
                      ss.mma_part + m.block_workspace_bytes() <= b.total);
            CHECK((m.block_workspace_bytes() > 0) == (z.block > 0) && m.block_workspace_bytes() <= b.workspace);
        }
    }
    // without the eval readout (serve: last-row logits only) the staged demand is a few KiB
    {
        EngineConfig c = cfg_of(BackendKind::Metal, 64);
        c.n_slots = 1;
        c.capacity = 1024;
        NemoModel m(ws, dir, pp, c);
        m.prefill(make_prompt(300, 92, V), 0);
        const Backend::ScratchStats ss = m.backend().scratch_stats();
        StagingShape sh = m.staging_shape();
        sh.logits_rows = 1;
        const StagingBound b = prefill_staging_bound(sh);
        std::printf("    serve-style prefill: staged demand %.1f KiB (bound D + 1 row %.1f KiB), stage peak %.2f MiB (bound %.2f)\n",
                    ss.stage_demand_peak / 1024.0, (b.shared_demand + b.readout) / 1024.0, ss.stage_peak / 1048576.0,
                    b.shared / 1048576.0);
        CHECK(ss.stage_demand_peak <= b.shared_demand + b.readout && ss.stage_peak <= b.shared);
    }
}

// perf-prefix-persist (item 7c): a slot's state exported to a file and imported into a FRESH
// Metal model (another slot) continues bitwise like the uninterrupted model (path a + decode)
// and like a fresh full prefill (path b on the restored GDP snapshot). The host writes the
// imported rows straight into the no-copy KV / GDP buffers the kernels read.
static void test_prefix_persist_metal() {
    const std::string dir = dir_of("model");
    WeightStore ws(dir);
    const ModelParams p = ModelParams::load(dir + "/params.json");
    const int V = p.vocab_size;
    const EngineConfig mc = cfg_of(BackendKind::Metal, 16);
    const std::vector<int32_t> P1 = make_prompt(32, 71, V), reply = make_prompt(5, 72, V), ext = make_prompt(13, 73, V),
                               ext2 = make_prompt(9, 74, V), dec = make_prompt(4, 75, V);
    auto same = [](const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && same_bits(a.data(), b.data(), a.size() * 4); };
    auto decode = [&](NemoModel& m, int slot) {
        std::vector<float> all;
        for (int32_t t : dec) {
            const std::vector<float>& l = m.decode_step(slot, t);
            all.insert(all.end(), l.begin(), l.end());
        }
        return all;
    };
    const std::string F = g_dir + "/prefix_state_metal.bin";
    NemoModel m1(ws, dir, p, mc);
    CHECK(m1.manifest_hash_ok() && m1.prefix_state_config().find("backend=metal\n") != std::string::npos);
    const std::vector<float> l1 = m1.prefill(P1, 0);
    m1.snapshot_gdp(0);
    for (int32_t t : reply) m1.decode_step(0, t);
    std::vector<int32_t> ids = P1;
    ids.insert(ids.end(), reply.begin(), reply.end());
    PrefixStateMeta meta;
    meta.manifest_hash = m1.manifest_hash();
    meta.capacity = mc.capacity;
    meta.ids = ids;
    meta.snap_len = int64_t(P1.size());
    meta.snap_logits = l1;
    meta.vocab = uint32_t(V);
    meta.dim = uint32_t(p.dim);
    meta.config = m1.prefix_state_config();
    std::string err;
    PrefixIoStats ws_st, rd_st;
    CHECK(write_prefix_state(F, meta, m1.export_slot_state(0, int64_t(ids.size()), 0, true), &err, &ws_st));
    const std::vector<float> la_ref = m1.prefill(ext, 0);
    const std::vector<float> da_ref = decode(m1, 0);
    NemoModel m2(ws, dir, p, mc);
    PrefixStateReader rd;
    CHECK(rd.open(F, &err));
    CHECK(rd.meta().config == m2.prefix_state_config() && rd.meta().manifest_hash == m2.manifest_hash());
    CHECK(rd.meta().region_bytes == m2.slot_state_layout(int64_t(ids.size()), 0, true));
    CHECK(rd.read_state(m2.import_slot_state(1, int64_t(ids.size()), 0, true), &err, &rd_st));
    CHECK(m2.pos(1) == int64_t(ids.size()) && m2.pos(0) == 0);
    CHECK(same(m2.prefill(ext, 1), la_ref));        // path a, other slot of a fresh model
    CHECK(same(decode(m2, 1), da_ref));
    m2.truncate(1, int64_t(P1.size()));             // path b on the restored snapshot
    m2.restore_gdp(1);
    const std::vector<float> lb = m2.prefill(ext2, 1);
    NemoModel m3(ws, dir, p, mc);
    std::vector<int32_t> full = P1;
    full.insert(full.end(), ext2.begin(), ext2.end());
    CHECK(same(lb, m3.prefill(full, 0)));           // == a fresh full prefill on Metal
    CHECK(same(decode(m2, 1), decode(m3, 0)));
    NemoModel c(ws, dir, p, cfg_of(BackendKind::Cpu, 16));
    CHECK(c.prefix_state_config() != m1.prefix_state_config());   // a CPU file never restores into Metal
    std::printf("    %llu B file, %llu B state: write %.2f ms (hash %.2f), read %.2f ms (hash %.2f)\n",
                static_cast<unsigned long long>(ws_st.bytes), static_cast<unsigned long long>(ws_st.state_bytes), ws_st.us / 1e3,
                ws_st.hash_us / 1e3, rd_st.us / 1e3, rd_st.hash_us / 1e3);
    ::unlink(F.c_str());
}

// perf2-prefix-spill: the bank swap on ONE live Metal model. Slot 0 holds conversation A; A is
// spilled to F; a side prompt B replaces it; on A's return B is spilled over the SAME file while a
// reader still holds A's inode open, and A is imported back into slot 0 from that reader. A then
// continues bitwise like an uninterrupted model (path a + decode, path b on its snapshot), and B
// (read back from F into slot 1) continues bitwise like a model that only ever ran B.
static void test_prefix_spill_metal() {
    const std::string dir = dir_of("model");
    WeightStore ws(dir);
    const ModelParams p = ModelParams::load(dir + "/params.json");
    const int V = p.vocab_size;
    const EngineConfig mc = cfg_of(BackendKind::Metal, 16);
    const std::vector<int32_t> P1 = make_prompt(32, 81, V), reply = make_prompt(5, 82, V), side = make_prompt(19, 83, V),
                               ext = make_prompt(13, 84, V), ext2 = make_prompt(9, 85, V), dec = make_prompt(4, 86, V);
    auto same = [](const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && same_bits(a.data(), b.data(), a.size() * 4); };
    auto decode = [&](NemoModel& m, int slot) {
        std::vector<float> all;
        for (int32_t t : dec) {
            const std::vector<float>& l = m.decode_step(slot, t);
            all.insert(all.end(), l.begin(), l.end());
        }
        return all;
    };
    auto meta_of = [&](NemoModel& m, const std::vector<int32_t>& ids, int64_t snap_len, const std::vector<float>& snap_logits) {
        PrefixStateMeta meta;
        meta.manifest_hash = m.manifest_hash();
        meta.capacity = mc.capacity;
        meta.ids = ids;
        meta.snap_len = snap_len;
        meta.snap_logits = snap_logits;
        meta.vocab = uint32_t(V);
        meta.dim = uint32_t(p.dim);
        meta.config = m.prefix_state_config();
        return meta;
    };
    std::vector<int32_t> A = P1;
    A.insert(A.end(), reply.begin(), reply.end());
    // references: A uninterrupted (path a, then path b on its snapshot); B alone
    NemoModel ra(ws, dir, p, mc);
    ra.prefill(P1, 0);
    for (int32_t t : reply) ra.decode_step(0, t);
    const std::vector<float> la_ref = ra.prefill(ext, 0);
    const std::vector<float> da_ref = decode(ra, 0);
    NemoModel rb(ws, dir, p, mc);
    rb.prefill(side, 0);
    const std::vector<float> lb_ref = rb.prefill(ext, 0);
    const std::vector<float> db_ref = decode(rb, 0);
    std::vector<int32_t> full = P1;
    full.insert(full.end(), ext2.begin(), ext2.end());
    NemoModel rf(ws, dir, p, mc);
    const std::vector<float> lf_ref = rf.prefill(full, 0);
    // the live model: A, spilled; then B in the same slot
    const std::string F = g_dir + "/prefix_spill_metal.bin";
    std::string err;
    NemoModel m(ws, dir, p, mc);
    const std::vector<float> l1 = m.prefill(P1, 0);
    m.snapshot_gdp(0);
    for (int32_t t : reply) m.decode_step(0, t);
    CHECK(write_prefix_state(F, meta_of(m, A, int64_t(P1.size()), l1), m.export_slot_state(0, int64_t(A.size()), 0, true), &err));
    m.reset(0);
    const std::vector<float> ls = m.prefill(side, 0);
    m.snapshot_gdp(0);
    // A returns: hold A's file open, spill B over the same path, import A from the held reader
    PrefixStateReader rd;
    CHECK(rd.open(F, &err) && rd.meta().ids == A);
    CHECK(write_prefix_state(F, meta_of(m, side, int64_t(side.size()), ls), m.export_slot_state(0, int64_t(side.size()), 0, true), &err));
    CHECK(rd.read_state(m.import_slot_state(0, int64_t(A.size()), 0, true), &err));
    CHECK(m.pos(0) == int64_t(A.size()));
    CHECK(same(m.prefill(ext, 0), la_ref));   // path a after the swap
    CHECK(same(decode(m, 0), da_ref));
    m.truncate(0, int64_t(P1.size()));        // path b on A's restored snapshot
    m.restore_gdp(0);
    CHECK(same(m.prefill(ext2, 0), lf_ref));
    // the file now holds B: it restores into the other slot of the same model
    PrefixStateReader rb2;
    CHECK(rb2.open(F, &err) && rb2.meta().ids == side && rb2.meta().snap_len == int64_t(side.size()));
    CHECK(rb2.read_state(m.import_slot_state(1, int64_t(side.size()), 0, true), &err));
    CHECK(same(m.prefill(ext, 1), lb_ref));
    CHECK(same(decode(m, 1), db_ref));
    CHECK(m.pos(0) == int64_t(P1.size() + ext2.size()));   // slot 0 untouched by slot 1's import
    if (!err.empty()) std::fprintf(stderr, "    error: %s\n", err.c_str());
    ::unlink(F.c_str());
}

// Block prefill (EngineConfig::prefill_block) on Metal: layer-major over many chunks == the chunked
// prefill BITWISE (every mixer / dense op keeps its chunk-sized call, experts are per-call exact),
// logits + GDP + KV + decode, for the exact, the serve (int8 + wide + tensor-unit dense) and the
// tensor-unit expert routes, on an arena smaller than one layer's union and with async IO.
static void test_prefill_block_metal() {
    const std::string dir = dir_of("model");
    WeightStore ws(dir);
    const ModelParams p = ModelParams::load(dir + "/params.json");
    const int V = p.vocab_size;
    const std::vector<int32_t> P = make_prompt(700, 4242, V);   // chunks of 64, the last one 60
    for (int route = 0; route < 3; ++route) {
        EngineConfig base = cfg_of(BackendKind::Metal, 64);
        base.n_slots = 1;
        base.capacity = 1024;
        if (route >= 1) {
            base.dense_quant = DenseQuant::Int8;
            base.dense_wide = true;
            base.backend_opts.mma_dense_min = 16;
        }
        if (route == 2) base.backend_opts.mma_experts_min = 16;
        auto run = [&](EngineConfig c, std::vector<uint8_t>* state, uint64_t* read) {
            NemoModel m(ws, dir, p, c);
            std::vector<std::vector<float>> out{m.prefill(P, 0)};
            const GdpStateStore& g = m.gdp_state();
            state->assign(g.block(0, 0), g.block(0, 0) + g.slot_stride());
            for (int l = 0; l < m.kv().n_layers(); ++l) {
                const KVView v = m.kv().view(l, 0, {0, 700});
                state->insert(state->end(), v.k, v.k + 700 * v.row_bytes);
                state->insert(state->end(), v.v, v.v + 700 * v.row_bytes);
            }
            for (int i = 0; i < 4; ++i) out.push_back(m.decode_step(0, 1100 + i));
            m.arena().wait_idle();
            CHECK(m.arena().pinned_slots() == 0 && m.arena().check_invariants().empty());
            *read = m.arena().stats().bytes_read;
            return out;
        };
        std::vector<uint8_t> s0, s1;
        uint64_t r0 = 0, r1 = 0;
        const auto ref = run(base, &s0, &r0);
        struct Case { int block; uint64_t slots; int io; };
        for (const Case& z : {Case{256, 48, 0}, Case{512, 48, 3}, Case{2048, 6, 2}, Case{2048, 600, 2}}) {
            EngineConfig c = base;
            c.prefill_block = z.block;
            c.arena_budget = z.slots * 16384;
            c.io_threads = z.io;
            const auto got = run(c, &s1, &r1);
            const bool same = got == ref, st = s0 == s1;
            CHECK(same && st);
            std::printf("    route %d block %4d, %3llu slots, %d io threads: logits + decode bitwise %s, KV + GDP bitwise %s; "
                        "expert reads %.1f -> %.1f MB\n", route, z.block, (unsigned long long)z.slots, z.io, same ? "yes" : "NO",
                        st ? "yes" : "NO", double(r0) / 1e6, double(r1) / 1e6);
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: test_metal_equiv <scratch dir> [test name substring]\n"); return 2; }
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
        {"model_vis", [](synth::MiniDims& d) { d.vis_layers = 2; }},   // + vision tower (hidden 64, 4 x 16)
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
        {"glue ops (norms, wide read/write, act, add, combine): Metal vs CPU", test_glue_ops},
        {"deferred execution: tickets, staging, register_const, batched experts", test_deferred},
        {"prefill batching: tiled dense, grouped experts, arena waves, residency", test_prefill_batching},
        {"experts wide: batched/grouped t2/t4/t8 bitwise per-call, real shape", test_experts_wide},
        {"experts mma: tensor-unit routed experts, numerics, routing, model", test_experts_mma},
        {"spec decode: shuffle-wide small-n dense kernels, GPU copy", test_sw_dense},
        {"lockstep (raw top-8 model): every forward op, both backends", [] { test_lockstep("model_sel"); }},
        {"lockstep (FP8 DSA projections, GDP lower bound)", [] { test_lockstep("model_f8"); test_lockstep("model_lb"); }},
        {"end to end: metal vs cpu logits, prefill chunk {1,64} + decode", test_end_to_end},
        {"block prefill == chunked prefill bitwise on Metal, all routes", test_prefill_block_metal},
        {"metal path, raw model: arena order, MTP greedy/oracle/sampled rollback", [] { test_metal_properties("model_sel", false); }},
        {"metal path, conditioned model: + MTP transcripts == cpu", [] { test_metal_properties("model", true); }},
        {"metal path: spec auto prefix resume (paths a/b) == fresh", test_metal_auto_resume},
        {"FP8 projections (F8 / BF16+qscale / BF16) on both backends", test_fp8},
        {"lm head ops: wide bf16 / int8 readout kernels, quantizer", test_lm_head_ops},
        {"lm head model: int8 head across backends, int8 vs bf16 head", test_lm_head_model},
        {"dense ops: wide fp8 (exact decode), int8 fallback kernels", test_dense_ops},
        {"dense group: matmul_group bitwise per-weight matmul, all routes", test_dense_group},
        {"dense model: int8 projections across backends, chunking, check", test_dense_model},
        {"wide small TB (verify n = 2..4): bitwise TB 8, model, timing", test_wide_small_tb},
        {"prefill mma: tensor-unit int8/fp8 projections, tails, split K, model", test_dense_mma},
        {"verify mma: 16-token tensor-unit tiles (mma_dense_small), routing, model", test_dense_mma_small},
        {"prefix checkpoints: GPU GDP copies, split prefill, restore + tail bitwise", test_prefix_ckpt},
        {"prefix checkpoints under spec auto: path k == fresh (TB + serve config)", test_metal_auto_prefix_ckpt},
        {"GDP decay lower bound on both backends", test_lower_bound},
        {"arena limits: maxBufferLength, bound_in_place, extended budget (perf-arena-automax)", test_arena_limits},
        {"timing: cpu vs metal per-op vs metal batched, by op class", test_timing},
        {"vision ops: rope (bitwise), flash attention, silu_mul, gelu", test_vision_ops},
        {"vision regions: unregister, covered, nested, outer lookup", test_vision_regions},
        {"vision tower + image prefill: Metal vs CPU, release", test_vision_model},
        {"vision decode: ImageIO PNG round trip == PIL composite", test_vision_decode},
        {"vision timing: real-dims attention + projections (synthetic)", test_vision_timing},
        {"prefix persist: export -> file -> import on Metal, bitwise path a / b", test_prefix_persist_metal},
        {"staging bound: measured Metal scratch <= prefill_staging_bound (perf2-budget-exact)", test_staging_bound},
        {"prefix spill: live-model swap over one file (held reader), bitwise path a / b", test_prefix_spill_metal},
    };
    int passed = 0, ran = 0;
    const char* only = argc > 2 ? argv[2] : nullptr;   // optional: run only tests whose name contains this
    for (const auto& [name, fn] : tests) {
        if (only && !std::strstr(name, only)) continue;
        ++ran;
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
    std::printf("%d/%d tests passed, %d checks, %d failed\n", passed, ran, g_checks, g_failed);
    return g_failed ? 1 : 0;
}
