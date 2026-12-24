// Long-context DSA validation (issue #2): the sparse-selection path past the top-k
// boundary, at the real DSA dims (16 q heads x 256, indexer 4 x 128, top-k 2048), on the
// CPU and Metal backends, plus long prompts through the synthetic mini-models.
//
// SYNTHETIC tensors / mini-models only. Nothing here opens weights/**, a real tekken.json,
// params.json or manifest.json, or ~/Downloads/**. Largest buffers: the op timing at
// 131,072 synthetic keys (17 MB indexer codes) and the 8,256-row KV planes (4.4 MB).
//
//   1. top-k at the boundary   N = p0 + n keys in {2048, 2049, 2050, 2080, 4096, 8192}:
//                              backend selection == exact top-k of the indexer scores
//   2. top-k ties              relu zeros and duplicate keys straddling the 2048th slot
//   3. sparse MQA              backend output == an independent CPU sparse attention over
//                              the same selected keys (engine fp8 KV codec)
//   4. layer pipeline          KVCache + IndexerCache, chunked prefill of 8,192 tokens +
//                              decode, exactly the op sequence of NemoModel's dsa_mixer
//   5. Metal op timing         informational: us per op vs context (decode / prefill shapes),
//                              plus exactness of the timed selections at 32K / 128K keys
//   5b. indexer routes         perf-dsa-indexer round: pre-round kernels == default routes ==
//                              forced routes (bitwise); 8 layers deferred: one private scores
//                              buffer, nothing staged
//   6. CPU mini-model          a prompt 16x the mini top-k == the independent RefModel bitwise
//   7. Metal mini-model        a prompt 10x the mini top-k (real head dims): per-op witness
//                              at long context, Metal vs CPU logits against a no-selection
//                              control, attribution of the drift by replaying the CPU's
//                              selections and fp8 K/V bytes in the Metal forward, chunk invariance
//
// usage: test_longctx <scratch dir> [--quick] [--no-metal]
//   --quick     smaller shapes (the ASan/UBSan run); --no-metal  CPU sections only
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#include "core/backend.hpp"
#include "core/cpu_ops.hpp"
#include "core/kvcache.hpp"
#include "core/model.hpp"
#include "core/sampler.hpp"
#include "core/schedule.hpp"
#include "core/weights.hpp"
#include "orch_ref.hpp"
#include "orch_synth.hpp"

using namespace nemo;
using testref::RefModel;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                                    \
    do {                                                                                                            \
        ++g_checks;                                                                                                 \
        if (!(c)) { ++g_failed; std::fprintf(stderr, "    CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); }     \
    } while (0)

static std::string g_dir;
static bool g_quick = false, g_metal = true;
static std::unique_ptr<Backend> g_cpu, g_mtl;

// Op tolerance shared with tests/test_metal_equiv.cpp (kTolOp): max elementwise relative
// error with a floor of 1e-2 * max|ref|.
constexpr double kTolOp = 5e-4;
// Near-tie window for Metal top-k (fp32 fma scores) vs the exact fp64 scores: a selection
// may differ from the exact one only by keys whose exact score is within this fraction of
// max|score| of the 2048th score.
constexpr double kTieWindow = 1e-5;

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
static double max_rss_mb() {
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
    return double(u.ru_maxrss) / 1048576.0;   // macOS: bytes
}

// ---- numerics helpers ------------------------------------------------------------------
struct Err {
    double max_rel = 0, l2 = 0, ref_max = 0;
    void merge(const Err& o) {
        max_rel = std::max(max_rel, o.max_rel);
        l2 = std::max(l2, o.l2);
        ref_max = std::max(ref_max, o.ref_max);
    }
};
template <class R>
static Err cmp(const float* a, const R* ref, size_t n) {
    Err e;
    for (size_t i = 0; i < n; ++i) e.ref_max = std::max(e.ref_max, std::fabs(double(ref[i])));
    const double floor = e.ref_max > 0 ? 1e-2 * e.ref_max : 1e-30;
    double dd = 0, rr = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(a[i]) - double(ref[i]);
        if (!std::isfinite(d)) { e.max_rel = e.l2 = INFINITY; return e; }
        dd += d * d;
        rr += double(ref[i]) * double(ref[i]);
        e.max_rel = std::max(e.max_rel, std::fabs(d) / std::max(std::fabs(double(ref[i])), floor));
    }
    e.l2 = rr > 0 ? std::sqrt(dd / rr) : std::sqrt(dd);
    return e;
}
static int argmax(const float* x, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i) if (x[i] > x[b]) b = i;
    return b;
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
};

// Page-aligned anonymous mapping the Metal backend binds in place (like the caches). The
// destructor keeps the address range reserved (PROT_NONE): a backend that still has it
// registered can never resolve a later allocation to these stale pages (see
// tests/test_metal_equiv.cpp Pages).
struct Pages {
    uint8_t* p = nullptr;
    size_t n = 0;
    explicit Pages(size_t bytes) : n((std::max<size_t>(bytes, 1) + 16383) / 16384 * 16384) {
        void* m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (m == MAP_FAILED) throw std::bad_alloc();
        p = static_cast<uint8_t*>(m);
    }
    ~Pages() {
        if (mmap(p, n, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0) == MAP_FAILED) munmap(p, n);
    }
    Pages(const Pages&) = delete;
    Pages& operator=(const Pages&) = delete;
    template <class T> T* as() const { return reinterpret_cast<T*>(p); }
};

// =====================================================================================
// Synthetic DSA layer inputs, deterministic per position (any row can be regenerated).
// Positions come in segments of 192 tokens, each on one of 12 "topics"; a key's main K and
// raw indexer key lean towards its topic, a query leans towards its own position's topic.
// So the indexer has real structure (same-topic keys anywhere in the context score high)
// and the 2048-key boundary falls inside the bulk of near-equal noise scores (the hard
// case for exact selection).
// =====================================================================================
struct Synth {
    ref::DsaDims d;
    static constexpr int kTopics = 12;
    std::vector<float> tk, ti;   // [kTopics, HD], [kTopics, DI], zero-mean (LayerNorm keeps them)
    std::vector<float> lnw, lnb;
    uint64_t seed;
    Synth(const ref::DsaDims& dd, uint64_t s) : d(dd), seed(s) {
        Gauss g(s);
        tk.resize(size_t(kTopics) * size_t(d.HD));
        ti.resize(size_t(kTopics) * size_t(d.DI));
        for (int c = 0; c < kTopics; ++c) {
            for (auto [v, n] : {std::pair{tk.data() + size_t(c) * size_t(d.HD), d.HD}, {ti.data() + size_t(c) * size_t(d.DI), d.DI}}) {
                double mu = 0;
                for (int i = 0; i < n; ++i) mu += (v[i] = g());
                mu /= n;
                for (int i = 0; i < n; ++i) v[i] -= float(mu);
            }
        }
        for (int i = 0; i < d.DI; ++i) {
            lnw.push_back(1.f + 0.1f * g());
            lnb.push_back(0.05f * g());
        }
    }
    int topic(int64_t t) const { return int(((uint64_t(t / 192) + 7) * 0x9E3779B97F4A7C15ull >> 33) % kTopics); }
    void kv(int64_t t, float* k, float* v, float* kraw) const {
        Gauss g(seed * 0x100000001B3ull ^ (uint64_t(t) * 0x9E3779B97F4A7C15ull + 1));
        const float* a = tk.data() + size_t(topic(t)) * size_t(d.HD);
        const float* b = ti.data() + size_t(topic(t)) * size_t(d.DI);
        for (int i = 0; i < d.HD; ++i) k[i] = a[i] + g();
        for (int i = 0; i < d.HD; ++i) v[i] = g();
        for (int i = 0; i < d.DI; ++i) kraw[i] = 1.5f * b[i] + g();
    }
    void query(int64_t t, float* q, float* qi, float* wi) const {
        Gauss g(seed * 0xC2B2AE3D27D4EB4Full ^ (uint64_t(t) * 0xD6E8FEB86659FD93ull + 3));
        const float* a = tk.data() + size_t(topic(t)) * size_t(d.HD);
        const float* b = ti.data() + size_t(topic(t)) * size_t(d.DI);
        for (int h = 0; h < d.HQ; ++h)
            for (int i = 0; i < d.HD; ++i) q[size_t(h) * size_t(d.HD) + size_t(i)] = 0.15f * a[i] + 0.5f * g();
        for (int h = 0; h < d.HI; ++h)
            for (int i = 0; i < d.DI; ++i) qi[size_t(h) * size_t(d.DI) + size_t(i)] = b[i] + g();
        for (int h = 0; h < d.HI; ++h) wi[h] = 0.5f + 0.5f * g();
    }
    // queries of rows [p0, p0+n)
    void queries(int64_t p0, int n, std::vector<float>& q, std::vector<float>& qi, std::vector<float>& wi) const {
        const size_t qd = size_t(d.HQ) * size_t(d.HD), id = size_t(d.HI) * size_t(d.DI);
        q.assign(size_t(n) * qd, 0.f);
        qi.assign(size_t(n) * id, 0.f);
        wi.assign(size_t(n) * size_t(d.HI), 0.f);
        for (int r = 0; r < n; ++r) query(p0 + r, &q[size_t(r) * qd], &qi[size_t(r) * id], &wi[size_t(r) * size_t(d.HI)]);
    }
};

// ---- the reference: exact indexer scores (fp64, ref::indexer_scores = the engine's CPU
// definition, itself verified against kernels/dsa/dsa_ref.py) and an INDEPENDENT selection
// (stable sort by score descending -> ties keep the lower position; ascending output).
static std::vector<double> ref_scores(const ref::DsaDims& d, const float* qi, const float* wi, const uint8_t* keys,
                                      const float* sc, int64_t t) {
    std::vector<float> q8(size_t(d.HI) * size_t(d.DI)), wp(size_t(d.HI));
    ref::indexer_q_quant(d, qi, wi, q8.data(), wp.data());
    std::vector<double> s;
    ref::indexer_scores(d, q8.data(), wp.data(), keys, sc, t, s);
    return s;
}
static std::vector<int32_t> exact_topk(const std::vector<double>& s, int K) {
    std::vector<int32_t> ix(s.size());
    std::iota(ix.begin(), ix.end(), 0);
    std::stable_sort(ix.begin(), ix.end(), [&](int32_t a, int32_t b) { return s[size_t(a)] > s[size_t(b)]; });
    const size_t m = std::min(s.size(), size_t(K));
    std::vector<int32_t> out(size_t(K), -1);
    std::copy(ix.begin(), ix.begin() + std::ptrdiff_t(m), out.begin());
    std::sort(out.begin(), out.begin() + std::ptrdiff_t(m));
    return out;
}

// Selection row contract (backend.hpp): ascending, unique, within [0, t], exactly
// min(t+1, K) entries, then -1 padding.
static bool row_well_formed(const int32_t* r, int K, int64_t t) {
    const int64_t m = std::min<int64_t>(t + 1, K);
    for (int64_t j = 0; j < K; ++j) {
        if (j < m) {
            if (r[j] < 0 || r[j] > t) return false;
            if (j > 0 && r[j] <= r[j - 1]) return false;
        } else if (r[j] != -1) {
            return false;
        }
    }
    return true;
}

struct TopkTally {
    int rows = 0, exact = 0, near_tie = 0, bad = 0, malformed = 0, selecting = 0;
    size_t keys_differ = 0;
    double worst_gap = 0;   // max |score - 2048th score| / max|score| over differing keys
    void merge(const TopkTally& o) {
        rows += o.rows; exact += o.exact; near_tie += o.near_tie; bad += o.bad; malformed += o.malformed;
        selecting += o.selecting; keys_differ += o.keys_differ; worst_gap = std::max(worst_gap, o.worst_gap);
    }
};
// Compare one selection row with the exact one. allow_ties: differing keys must lie within
// the near-tie window of the exact K-th score (fp32 vs fp64 scores).
static void tally_row(const std::vector<double>& s, const std::vector<int32_t>& ex, const int32_t* got, int K, int64_t t,
                      bool allow_ties, TopkTally& c) {
    ++c.rows;
    if (t + 1 > K) ++c.selecting;
    if (!row_well_formed(got, K, t)) { ++c.malformed; ++c.bad; return; }
    if (std::equal(ex.begin(), ex.end(), got)) { ++c.exact; return; }
    const int64_t m = std::min<int64_t>(t + 1, K);
    std::vector<int32_t> diff;
    std::set_symmetric_difference(ex.begin(), ex.begin() + m, got, got + m, std::back_inserter(diff));
    c.keys_differ += diff.size();
    double kth = INFINITY, mx = 0;
    for (int64_t j = 0; j < m; ++j) kth = std::min(kth, s[size_t(ex[size_t(j)])]);
    for (double x : s) mx = std::max(mx, std::fabs(x));
    double gap = 0;
    for (int32_t x : diff) gap = std::max(gap, std::fabs(s[size_t(x)] - kth) / (mx > 0 ? mx : 1.0));
    c.worst_gap = std::max(c.worst_gap, gap);
    if (allow_ties && gap <= kTieWindow) ++c.near_tie;
    else ++c.bad;
}

// Independent sparse attention (fp64) for one query at position t over the selected rows:
// rows decoded with the engine's KV codec (ref::kv_plane_decode: e4m3 * pow2 group scale),
// softmax(q . k / sqrt(HD)) over the selection, out = sum p v.
static void ref_mqa(const ref::DsaDims& d, const float* q, const uint8_t* kr, const uint8_t* vr, size_t rb, const int32_t* idx,
                    int64_t t, std::vector<double>& out) {
    std::vector<int32_t> sel;
    for (int j = 0; j < d.topk; ++j)
        if (idx[j] >= 0 && idx[j] <= t) sel.push_back(idx[j]);
    const size_t HD = size_t(d.HD), n = sel.size();
    out.assign(size_t(d.HQ) * HD, 0.0);
    if (!n) return;
    std::vector<float> kd(n * HD), vd(n * HD);
    for (size_t j = 0; j < n; ++j) {
        ref::kv_plane_decode(d, kr + size_t(sel[j]) * rb, &kd[j * HD]);
        ref::kv_plane_decode(d, vr + size_t(sel[j]) * rb, &vd[j * HD]);
    }
    const double inv = 1.0 / std::sqrt(double(d.HD));
    std::vector<double> lg(n);
    for (int h = 0; h < d.HQ; ++h) {
        const float* qh = q + size_t(h) * HD;
        double mx = -INFINITY;
        for (size_t j = 0; j < n; ++j) {
            double a = 0;
            for (size_t i = 0; i < HD; ++i) a += double(qh[i]) * double(kd[j * HD + i]);
            lg[j] = a * inv;
            mx = std::max(mx, lg[j]);
        }
        double den = 0;
        for (size_t j = 0; j < n; ++j) den += (lg[j] = std::exp(lg[j] - mx));
        double* o = &out[size_t(h) * HD];
        for (size_t j = 0; j < n; ++j)
            for (size_t i = 0; i < HD; ++i) o[i] += lg[j] / den * double(vd[j * HD + i]);
    }
}

// =====================================================================================
// Shared long fixture: 8,256 positions of indexer keys (CPU-encoded) and KV plane rows,
// in registered pages (the Metal backend binds them in place, as the engine's caches).
// =====================================================================================
struct LongFixture {
    static constexpr int64_t kN = 8256;
    ref::DsaDims d;
    Synth syn;
    size_t rb;
    Pages keys, scales, kp, vp;
    LongFixture() : syn(dims(), 2026), rb(size_t(dims().kv_plane_row_bytes())), keys(size_t(kN) * 128), scales(size_t(kN) * 4),
                    kp(size_t(kN) * rb), vp(size_t(kN) * rb) {
        d = dims();
        std::vector<float> k(size_t(kN) * size_t(d.HD)), v(k.size()), kr(size_t(kN) * size_t(d.DI));
        for (int64_t t = 0; t < kN; ++t)
            syn.kv(t, &k[size_t(t) * size_t(d.HD)], &v[size_t(t) * size_t(d.HD)], &kr[size_t(t) * size_t(d.DI)]);
        g_cpu->dsa_indexer_k_append(d, int(kN), kr.data(), syn.lnw.data(), syn.lnb.data(), 1e-6f, keys.p, scales.as<float>());
        g_cpu->dsa_kv_append(d, int(kN), k.data(), v.data(), kp.p, vp.p, rb, 0.f);
        if (g_mtl) {
            for (const Pages* pg : {&keys, &scales, &kp, &vp}) g_mtl->register_region(pg->p, pg->n);
            // the Metal append ops on the same inputs: KV bit-exact, indexer keys within one e4m3 step
            Pages mk(size_t(kN) * rb), mv(size_t(kN) * rb), mi(size_t(kN) * 128), ms(size_t(kN) * 4);
            for (const Pages* pg : {&mk, &mv, &mi, &ms}) g_mtl->register_region(pg->p, pg->n);
            g_mtl->dsa_kv_append(d, int(kN), k.data(), v.data(), mk.p, mv.p, rb, 0.f);
            g_mtl->dsa_indexer_k_append(d, int(kN), kr.data(), syn.lnw.data(), syn.lnb.data(), 1e-6f, mi.p, ms.as<float>());
            const bool kv_same = std::memcmp(mk.p, kp.p, size_t(kN) * rb) == 0 && std::memcmp(mv.p, vp.p, size_t(kN) * rb) == 0;
            size_t diff = 0, far = 0;
            for (size_t i = 0; i < size_t(kN) * 128; ++i) {
                if (mi.p[i] == keys.p[i]) continue;
                ++diff;
                const float a = ref::fp8_e4m3_decode(mi.p[i]), b = ref::fp8_e4m3_decode(keys.p[i]);
                if (std::fabs(a - b) > 0.125f * std::fabs(b) + 1e-6f) ++far;
            }
            const bool sc_same = std::memcmp(ms.p, scales.p, size_t(kN) * 4) == 0;
            CHECK(kv_same && far == 0 && diff * 1000 <= size_t(kN) * 128 && sc_same);
            std::printf("    metal appends of %lld positions: KV planes %s; indexer codes %zu/%lld differ by one e4m3 step (0 further), scales %s\n",
                        (long long)kN, kv_same ? "bit-exact" : "DIFFER", diff, (long long)kN * 128, sc_same ? "identical" : "DIFFER");
            for (const Pages* pg : {&mk, &mv, &mi, &ms}) g_mtl->unregister_region(pg->p, pg->n);
        }
    }
    ~LongFixture() {
        if (g_mtl)
            for (const Pages* pg : {&keys, &scales, &kp, &vp}) g_mtl->unregister_region(pg->p, pg->n);
    }
    static ref::DsaDims dims() { return ref::DsaDims{}; }   // real: 16 x 256, indexer 4 x 128, top-k 2048, group 128
    const float* sc() const { return scales.as<float>(); }
};
static LongFixture* g_fx = nullptr;

// =====================================================================================
// 1. top-k at the boundary
// =====================================================================================
static void test_topk_boundary() {
    const LongFixture& F = *g_fx;
    const ref::DsaDims& d = F.d;
    const int K = d.topk;
    struct Shape { int64_t p0; int n; };
    std::vector<Shape> shapes;
    for (int64_t N : {2048, 2049, 2050, 4096, 8192})
        for (int n : {1, 8, 64}) {
            if (g_quick && n == 64) continue;
            shapes.push_back({N - n, n});
        }
    shapes.push_back({2016, 64});   // one prefill chunk across the boundary: rows 2016..2079 (n = 2017..2080 keys)
    TopkTally tc, tm;
    std::vector<float> q, qi, wi;
    int dropped_ok = -1;
    for (const Shape& sh : shapes) {
        F.syn.queries(sh.p0, sh.n, q, qi, wi);
        std::vector<int32_t> ic(size_t(sh.n) * size_t(K)), im(ic.size(), 7);
        g_cpu->dsa_indexer_topk(d, sh.n, sh.p0, qi.data(), wi.data(), F.keys.p, F.sc(), ic.data());
        if (g_mtl) g_mtl->dsa_indexer_topk(d, sh.n, sh.p0, qi.data(), wi.data(), F.keys.p, F.sc(), im.data());
        TopkTally rc, rm;
        for (int r = 0; r < sh.n; ++r) {
            const int64_t t = sh.p0 + r;
            const std::vector<double> s = ref_scores(d, &qi[size_t(r) * size_t(d.HI * d.DI)], &wi[size_t(r) * size_t(d.HI)], F.keys.p, F.sc(), t);
            const std::vector<int32_t> ex = exact_topk(s, K);
            tally_row(s, ex, &ic[size_t(r) * size_t(K)], K, t, false, rc);
            if (g_mtl) tally_row(s, ex, &im[size_t(r) * size_t(K)], K, t, true, rm);
            if (t == 2048 && dropped_ok < 0) {   // the first selecting row drops exactly one key: the minimum
                std::vector<char> in(2049, 0);
                for (int j = 0; j < K; ++j) in[size_t(ic[size_t(r) * size_t(K) + size_t(j)])] = 1;
                int64_t dropped = -1, nd = 0;
                for (int64_t x = 0; x <= 2048; ++x) if (!in[size_t(x)]) { dropped = x; ++nd; }
                int64_t want = 0;   // lowest score; among equal lowest, the HIGHEST position loses
                for (int64_t x = 1; x <= 2048; ++x) if (s[size_t(x)] <= s[size_t(want)]) want = x;
                dropped_ok = nd == 1 && dropped == want;
                std::printf("    t=2048 (2049 visible keys): dropped key %lld, score %.5f = min %.5f -> %s\n", (long long)dropped,
                            dropped >= 0 ? s[size_t(dropped)] : NAN, s[size_t(want)], dropped_ok ? "ok" : "WRONG");
            }
        }
        std::printf("    p0 %5lld n %2d (keys %5lld..%5lld): cpu exact %d/%d", (long long)sh.p0, sh.n, (long long)sh.p0 + 1,
                    (long long)sh.p0 + sh.n, rc.exact, rc.rows);
        if (g_mtl) std::printf(" | metal exact %d/%d, near-tie %d (%zu keys), wrong %d", rm.exact, rm.rows, rm.near_tie, rm.keys_differ, rm.bad);
        std::printf(" | %d rows selecting\n", rc.selecting);
        tc.merge(rc);
        tm.merge(rm);
    }
    CHECK(dropped_ok == 1);
    CHECK(tc.rows > 0 && tc.exact == tc.rows && tc.malformed == 0);
    CHECK(tc.selecting > 0 && tc.selecting < tc.rows);   // both sides of the boundary covered
    if (g_mtl) {
        CHECK(tm.bad == 0 && tm.malformed == 0 && tm.exact + tm.near_tie == tm.rows);
        CHECK(tm.exact * 10 >= tm.rows * 9);   // near-ties are the exception, not the rule
    }
    std::printf("    total: cpu %d/%d rows == exact top-%d (%d past the boundary)", tc.exact, tc.rows, K, tc.selecting);
    if (g_mtl)
        std::printf("; metal %d exact + %d near-tie rows (%zu keys swapped at |ds| <= %.1e of max|s|, worst %.1e), %d wrong",
                    tm.exact, tm.near_tie, tm.keys_differ, kTieWindow, tm.worst_gap, tm.bad);
    std::printf("\n");
}

// =====================================================================================
// 2. ties straddling the 2048th slot: the expected set is built by RULE (not by sorting)
// =====================================================================================
static void test_topk_ties() {
    ref::DsaDims d = LongFixture::dims();
    const int K = d.topk, N = 4096, DI = d.DI;
    std::vector<float> u(static_cast<size_t>(DI)), ones(static_cast<size_t>(DI), 1.f), zeros(static_cast<size_t>(DI), 0.f);
    for (int i = 0; i < DI; ++i) u[size_t(i)] = (i % 2) ? -1.f : 1.f;   // zero mean: LayerNorm keeps the direction
    Gauss g(99);
    Pages keys(size_t(N) * size_t(DI)), sc(size_t(N) * 4);
    if (g_mtl) { g_mtl->register_region(keys.p, keys.n); g_mtl->register_region(sc.p, sc.n); }
    auto encode = [&](const std::vector<float>& kr) {
        g_cpu->dsa_indexer_k_append(d, N, kr.data(), ones.data(), zeros.data(), 1e-6f, keys.p, sc.as<float>());
    };
    auto run = [&](const char* name, const std::vector<int32_t>& want, const std::vector<float>& wvec) {
        // queries: every head = u, head weights wvec; rows 4088..4095 (chunk) and 4095 (decode)
        for (int n : {1, 8}) {
            const int64_t p0 = N - n;
            std::vector<float> qi(size_t(n) * size_t(d.HI) * size_t(DI)), wi(size_t(n) * size_t(d.HI));
            for (int r = 0; r < n; ++r)
                for (int h = 0; h < d.HI; ++h) {
                    std::copy(u.begin(), u.end(), qi.begin() + std::ptrdiff_t((size_t(r) * size_t(d.HI) + size_t(h)) * size_t(DI)));
                    wi[size_t(r) * size_t(d.HI) + size_t(h)] = wvec[size_t(h)];
                }
            std::vector<int32_t> ic(size_t(n) * size_t(K)), im(ic.size());
            g_cpu->dsa_indexer_topk(d, n, p0, qi.data(), wi.data(), keys.p, sc.as<float>(), ic.data());
            if (g_mtl) g_mtl->dsa_indexer_topk(d, n, p0, qi.data(), wi.data(), keys.p, sc.as<float>(), im.data());
            // only the last row sees all N keys; earlier rows: the rule applied to their prefix
            const int r = n - 1;
            const bool cpu_ok = std::equal(want.begin(), want.end(), ic.begin() + std::ptrdiff_t(size_t(r) * size_t(K)));
            const bool mtl_ok = !g_mtl || std::equal(want.begin(), want.end(), im.begin() + std::ptrdiff_t(size_t(r) * size_t(K)));
            bool rows_same = true;   // all rows: cpu == metal exactly (exact ties are exact in fp32 too)
            if (g_mtl) rows_same = ic == im;
            CHECK(cpu_ok && mtl_ok && rows_same);
            std::printf("    %-46s n=%d: cpu %s, metal %s, all rows cpu==metal %s\n", name, n, cpu_ok ? "== rule" : "WRONG",
                        g_mtl ? (mtl_ok ? "== rule" : "WRONG") : "skipped", rows_same ? "yes" : "NO");
        }
    };
    // (a) relu zeros: 1000 keys aligned with u (score > 0); every other key anti-aligned, so every
    //     head's dot is < 0 and its score is exactly 0 (-0 with a negative head weight).
    //     Expected: the 1000 positives + the 1048 LOWEST-position zero keys.
    std::vector<float> kr(size_t(N) * size_t(DI));
    std::vector<char> pos(size_t(N), 0);
    for (int t = 0; t < N; ++t) pos[size_t(t)] = (t % 4 == 1 && t < 4000);
    for (int t = 0; t < N; ++t)
        for (int i = 0; i < DI; ++i) kr[size_t(t) * size_t(DI) + size_t(i)] = (pos[size_t(t)] ? 3.f : -3.f) * u[size_t(i)] + 0.3f * g();
    encode(kr);
    std::vector<int32_t> want;
    {
        int zeros_needed = K - 1000;
        for (int t = 0; t < N; ++t) {
            if (pos[size_t(t)]) want.push_back(t);
            else if (zeros_needed > 0) { want.push_back(t); --zeros_needed; }
        }
        std::sort(want.begin(), want.end());
    }
    CHECK(int(want.size()) == K);
    run("(a) relu-zero ties, weights > 0", want, {1.f, 0.5f, 2.f, 1.f});
    run("(a) relu-zero ties, one weight < 0 (-0 scores)", want, {1.f, -0.5f, 2.f, 1.f});
    // (b) duplicate keys: 1500 distinct high keys at random positions, every other position holds
    //     the SAME mid key (identical row -> identical score, exactly). Expected: the 1500 + the
    //     548 lowest-position duplicates.
    Rng pr(5);
    std::vector<char> high(size_t(N), 0);
    for (int c = 0; c < 1500;) {
        const size_t t = size_t(pr.next() % uint64_t(N));
        if (!high[t]) { high[t] = 1; ++c; }
    }
    std::vector<float> mid(static_cast<size_t>(DI));
    for (int i = 0; i < DI; ++i) mid[size_t(i)] = u[size_t(i)] + 1.2f * g();
    for (int t = 0; t < N; ++t)
        for (int i = 0; i < DI; ++i)
            kr[size_t(t) * size_t(DI) + size_t(i)] = high[size_t(t)] ? 3.f * u[size_t(i)] + 0.3f * g() : mid[size_t(i)];
    encode(kr);
    want.clear();
    {
        int dup_needed = K - 1500;
        for (int t = 0; t < N; ++t) {
            if (high[size_t(t)]) want.push_back(t);
            else if (dup_needed > 0) { want.push_back(t); --dup_needed; }
        }
    }
    {   // sanity of the construction: every high key outscores the duplicate
        std::vector<float> qi(size_t(d.HI) * size_t(DI)), wv{1.f, 0.5f, 2.f, 1.f};
        for (int h = 0; h < d.HI; ++h) std::copy(u.begin(), u.end(), qi.begin() + std::ptrdiff_t(size_t(h) * size_t(DI)));
        const std::vector<double> s = ref_scores(d, qi.data(), wv.data(), keys.p, sc.as<float>(), N - 1);
        double hmin = INFINITY, dupv = NAN;
        for (int t = 0; t < N; ++t) {
            if (high[size_t(t)]) hmin = std::min(hmin, s[size_t(t)]);
            else dupv = s[size_t(t)];
        }
        CHECK(hmin > dupv && dupv > 0);
    }
    run("(b) duplicate keys at the boundary", want, {1.f, 0.5f, 2.f, 1.f});
    if (g_mtl) { g_mtl->unregister_region(keys.p, keys.n); g_mtl->unregister_region(sc.p, sc.n); }
}

// =====================================================================================
// 3. sparse MQA over the selected keys == independent reference over the same keys
// =====================================================================================
static void test_sparse_mqa() {
    const LongFixture& F = *g_fx;
    const ref::DsaDims& d = F.d;
    const int K = d.topk;
    const size_t qd = size_t(d.HQ) * size_t(d.HD);
    Err ec, em;
    double sel_vs_dense = 0, ctrl = INFINITY;
    int rows = 0;
    std::vector<float> q, qi, wi;
    for (int64_t N : {2048, 2049, 4096, 8192})
        for (int n : {1, 8, 64}) {
            if (g_quick && n == 64) continue;
            const int64_t p0 = N - n;
            F.syn.queries(p0, n, q, qi, wi);
            std::vector<int32_t> idx(size_t(n) * size_t(K));
            g_cpu->dsa_indexer_topk(d, n, p0, qi.data(), wi.data(), F.keys.p, F.sc(), idx.data());
            std::vector<float> oc(size_t(n) * qd), om(oc.size(), NAN);
            g_cpu->dsa_sparse_mqa(d, n, p0, q.data(), F.kp.p, F.vp.p, F.rb, idx.data(), oc.data());
            if (g_mtl) g_mtl->dsa_sparse_mqa(d, n, p0, q.data(), F.kp.p, F.vp.p, F.rb, idx.data(), om.data());
            Err rc, rm;
            std::vector<double> rv;
            for (int r = 0; r < n; ++r) {
                const int64_t t = p0 + r;
                ref_mqa(d, &q[size_t(r) * qd], F.kp.p, F.vp.p, F.rb, &idx[size_t(r) * size_t(K)], t, rv);
                rc.merge(cmp(&oc[size_t(r) * qd], rv.data(), qd));
                if (g_mtl) rm.merge(cmp(&om[size_t(r) * qd], rv.data(), qd));
                ++rows;
                if (r == n - 1 && N == 8192) {
                    // the selection matters: dense causal attention over all 8192 keys differs
                    std::vector<int32_t> all(size_t(t + 1));
                    std::iota(all.begin(), all.end(), 0);
                    ref::DsaDims dd = d;
                    dd.topk = int(t + 1);
                    std::vector<double> dense;
                    ref_mqa(dd, &q[size_t(r) * qd], F.kp.p, F.vp.p, F.rb, all.data(), t, dense);
                    std::vector<float> df(dense.begin(), dense.end());
                    sel_vs_dense = cmp(df.data(), rv.data(), qd).l2;
                    // negative control: swap the selected key the head-0 query weights most for an
                    // unselected one -> the reference moves far beyond the op tolerance
                    std::vector<int32_t> alt(&idx[size_t(r) * size_t(K)], &idx[size_t(r + 1) * size_t(K)]);
                    std::set<int32_t> in(alt.begin(), alt.end());
                    int32_t outside = 0;
                    while (in.count(outside)) ++outside;
                    std::vector<float> kd(size_t(d.HD));
                    double best = -INFINITY;
                    size_t bj = 0;
                    for (size_t j = 0; j < alt.size(); ++j) {
                        ref::kv_plane_decode(d, F.kp.p + size_t(alt[j]) * F.rb, kd.data());
                        double a = 0;
                        for (int i = 0; i < d.HD; ++i) a += double(q[size_t(r) * qd + size_t(i)]) * kd[size_t(i)];
                        if (a > best) { best = a; bj = j; }
                    }
                    alt[bj] = outside;
                    std::sort(alt.begin(), alt.end());
                    std::vector<double> moved;
                    ref_mqa(d, &q[size_t(r) * qd], F.kp.p, F.vp.p, F.rb, alt.data(), t, moved);
                    std::vector<float> mf(moved.begin(), moved.end());
                    ctrl = cmp(mf.data(), rv.data(), qd).max_rel;
                }
            }
            std::printf("    N %5lld, %2d queries: cpu rel %.1e (L2 %.1e)", (long long)N, n, rc.max_rel, rc.l2);
            if (g_mtl) std::printf(" | metal (MMA kernel, in-place planes) rel %.1e (L2 %.1e)", rm.max_rel, rm.l2);
            std::printf("\n");
            ec.merge(rc);
            em.merge(rm);
        }
    CHECK(ec.max_rel < 1e-5);
    if (g_mtl) CHECK(em.max_rel < kTolOp);
    CHECK(sel_vs_dense > 1e-2);
    CHECK(ctrl > 20 * kTolOp);
    std::printf("    %d query rows: cpu max rel %.1e (tol 1e-5), metal max rel %.1e (tol %.0e); at N=8192 top-2048 vs dense"
                " attention rel-L2 %.2f (selection is in effect); control (one top key swapped out) moves the reference by %.1e\n",
                rows, ec.max_rel, g_mtl ? em.max_rel : 0.0, kTolOp, sel_vs_dense, ctrl);
}

// =====================================================================================
// 4. the DSA layer op sequence over KVCache + IndexerCache: chunked prefill + decode
// =====================================================================================
struct PipeOut {
    std::map<int64_t, std::vector<int32_t>> idx;   // sampled rows
    std::map<int64_t, std::vector<float>> out;
};
// Runs NemoModel::dsa_mixer's cache/op sequence for positions [0, N) in `chunk`-token chunks,
// then `dec` single-token decode steps. compute(p0, n) says whether to run the top-k + MQA
// for that chunk (the appends always run: every later query reads those rows).
static void run_pipeline(Backend& be, const Synth& syn, int64_t N, int chunk, int dec, KVCache& kv, IndexerCache& ic,
                         const std::set<int64_t>& sample, const std::function<bool(int64_t, int)>& compute, PipeOut& po) {
    const ref::DsaDims& d = syn.d;
    const size_t rb = kv.row_bytes(), qd = size_t(d.HQ) * size_t(d.HD);
    std::vector<float> k, v, kr, q, qi, wi, att;
    std::vector<int32_t> idx;
    auto step = [&](int64_t p0, int n) {
        k.assign(size_t(n) * size_t(d.HD), 0.f);
        v.assign(k.size(), 0.f);
        kr.assign(size_t(n) * size_t(d.DI), 0.f);
        for (int r = 0; r < n; ++r) syn.kv(p0 + r, &k[size_t(r) * size_t(d.HD)], &v[size_t(r) * size_t(d.HD)], &kr[size_t(r) * size_t(d.DI)]);
        KVSpan span = kv.reserve(0, 0, n);
        be.dsa_kv_append(d, n, k.data(), v.data(), span.k, span.v, rb, 0.f);
        IndexerSpan is = ic.reserve(0, 0, n);
        be.dsa_indexer_k_append(d, n, kr.data(), syn.lnw.data(), syn.lnb.data(), 1e-6f, is.key, is.scale);
        if (!compute(p0, n)) return;
        syn.queries(p0, n, q, qi, wi);
        idx.assign(size_t(n) * size_t(d.topk), 0);
        const IndexerView iv = ic.view(0, 0, {0, p0 + n});
        be.dsa_indexer_topk(d, n, p0, qi.data(), wi.data(), iv.key, iv.scale, idx.data());
        att.assign(size_t(n) * qd, NAN);
        const KVView view = kv.view(0, 0, {0, p0 + n});
        be.dsa_sparse_mqa(d, n, p0, q.data(), view.k, view.v, rb, idx.data(), att.data());
        for (int r = 0; r < n; ++r)
            if (sample.count(p0 + r)) {
                po.idx[p0 + r].assign(idx.begin() + std::ptrdiff_t(size_t(r) * size_t(d.topk)), idx.begin() + std::ptrdiff_t(size_t(r + 1) * size_t(d.topk)));
                po.out[p0 + r].assign(att.begin() + std::ptrdiff_t(size_t(r) * qd), att.begin() + std::ptrdiff_t(size_t(r + 1) * qd));
            }
    };
    for (const TokenRange& r : chunk_ranges(0, N, chunk)) step(r.begin, int(r.n()));
    for (int i = 0; i < dec; ++i) step(N + i, 1);
}

static void check_pipeline(const char* tag, const Synth& syn, const KVCache& kv, const IndexerCache& ic, const PipeOut& po,
                           bool allow_ties, double tol) {
    const ref::DsaDims& d = syn.d;
    const size_t qd = size_t(d.HQ) * size_t(d.HD);
    TopkTally tt;
    Err e;
    std::vector<float> q, qi, wi;
    const int64_t len = kv.length(0, 0);
    const KVView view = kv.view(0, 0, {0, len});
    const IndexerView iv = ic.view(0, 0, {0, len});
    for (const auto& [t, sel] : po.idx) {
        syn.queries(t, 1, q, qi, wi);
        const std::vector<double> s = ref_scores(d, qi.data(), wi.data(), iv.key, iv.scale, t);
        tally_row(s, exact_topk(s, d.topk), sel.data(), d.topk, t, allow_ties, tt);
        std::vector<double> rv;
        ref_mqa(d, q.data(), view.k, view.v, view.row_bytes, sel.data(), t, rv);   // over the op's own selection
        e.merge(cmp(po.out.at(t).data(), rv.data(), qd));
    }
    CHECK(tt.rows == int(po.idx.size()) && tt.rows > 0 && tt.bad == 0 && tt.malformed == 0);
    CHECK(e.max_rel < tol);
    std::printf("    [%s] %d sampled rows (%d past the boundary): top-k exact %d, near-tie %d, wrong %d; MQA rel %.1e (tol %.0e)\n",
                tag, tt.rows, tt.selecting, tt.exact, tt.near_tie, tt.bad, e.max_rel, tol);
}

static void test_layer_pipeline() {
    const ref::DsaDims d = LongFixture::dims();
    const Synth syn(d, 77);
    const int64_t N = g_quick ? 4096 : 8192;
    const int dec = 4;
    const size_t rb = size_t(d.kv_plane_row_bytes());
    std::set<int64_t> sample = {0, 1, 1000, 2046, 2047, 2048, 2049, 2050, 3071, N - 2, N - 1};
    for (int i = 0; i < dec; ++i) sample.insert(N + i);
    if (!g_quick) sample.insert({4095, 4096, 6143});
    // CPU: appends for every chunk; top-k + MQA only for the chunks holding the sampled rows
    // near the boundary and at the end (48-token chunks: [2016, 2064) spans the 2048-key
    // boundary, the prompt ends in a partial chunk) and for every decode step.
    {
        KVCache kv(KVCache::Config{1, 1, N + dec, 1, int(rb)});
        IndexerCache ic(IndexerCache::Config{1, 1, N + dec, 1, d.DI});
        PipeOut po;
        const Clock::time_point t0 = Clock::now();
        std::set<int64_t> s2;
        for (int64_t t : sample) if ((t >= 2016 && t < 2064) || t >= N - 2) s2.insert(t);
        run_pipeline(*g_cpu, syn, N, 48, dec, kv, ic, s2,
                     [&](int64_t p0, int n) {
                         auto it = s2.lower_bound(p0);
                         return it != s2.end() && *it < p0 + n;
                     }, po);
        const double ms = ms_since(t0);
        check_pipeline("cpu", syn, kv, ic, po, false, 1e-5);
        std::printf("    [cpu] prefill %lld tok in 48-token chunks (top-k + MQA on the chunks holding sampled rows) + %d decode"
                    " steps: %.0f ms; KV %.1f MB + indexer %.2f MB reserved\n",
                    (long long)N, dec, ms, double(kv.reserved_bytes()) / 1e6, double(ic.reserved_bytes()) / 1e6);
    }
    if (!g_mtl) return;
    // Metal: the whole prefill (every chunk computes, like NemoModel) in 512-token chunks with
    // the cache planes registered (in place), then decode.
    {
        KVCache kv(KVCache::Config{1, 1, N + dec, 1, int(rb)});
        IndexerCache ic(IndexerCache::Config{1, 1, N + dec, 1, d.DI});
        const std::pair<void*, size_t> regs[] = {{kv.k_base(0), kv.layer_mapped_bytes()}, {kv.v_base(0), kv.layer_mapped_bytes()},
                                                 {ic.key_base(0), ic.key_mapped_bytes()}, {ic.scale_base(0), ic.scale_mapped_bytes()}};
        for (const auto& [p, n] : regs) g_mtl->register_region(p, n);
        PipeOut po;
        const Clock::time_point t0 = Clock::now();
        run_pipeline(*g_mtl, syn, N, 512, dec, kv, ic, sample, [](int64_t, int) { return true; }, po);
        const double ms = ms_since(t0);
        check_pipeline("metal", syn, kv, ic, po, true, kTolOp);
        // the cache bytes the Metal ops wrote == the CPU encoders on the same inputs
        std::vector<float> k(size_t(N + dec) * size_t(d.HD)), v(k.size()), kr(size_t(N + dec) * size_t(d.DI));
        for (int64_t t = 0; t < N + dec; ++t) syn.kv(t, &k[size_t(t) * size_t(d.HD)], &v[size_t(t) * size_t(d.HD)], &kr[size_t(t) * size_t(d.DI)]);
        std::vector<uint8_t> kc(size_t(N + dec) * rb), vc(kc.size()), icodes(size_t(N + dec) * size_t(d.DI));
        std::vector<float> isc(static_cast<size_t>(N + dec));
        g_cpu->dsa_kv_append(d, int(N + dec), k.data(), v.data(), kc.data(), vc.data(), rb, 0.f);
        g_cpu->dsa_indexer_k_append(d, int(N + dec), kr.data(), syn.lnw.data(), syn.lnb.data(), 1e-6f, icodes.data(), isc.data());
        const KVView view = kv.view(0, 0, {0, N + dec});
        const IndexerView iv = ic.view(0, 0, {0, N + dec});
        const bool kv_same = std::memcmp(view.k, kc.data(), kc.size()) == 0 && std::memcmp(view.v, vc.data(), vc.size()) == 0;
        size_t far = 0;
        for (size_t i = 0; i < icodes.size(); ++i) {
            const float a = ref::fp8_e4m3_decode(iv.key[i]), b = ref::fp8_e4m3_decode(icodes[i]);
            if (std::fabs(a - b) > 0.125f * std::fabs(b) + 1e-6f) ++far;
        }
        CHECK(kv_same && far == 0);
        std::printf("    [metal] prefill %lld tok in 512-token chunks (all %lld rows select + attend) + %d decode steps: %.0f ms;"
                    " cache planes vs CPU encoders: KV %s, indexer within one e4m3 step %s\n",
                    (long long)N, (long long)N, dec, ms, kv_same ? "bit-exact" : "DIFFER", far == 0 ? "yes" : "NO");
        for (const auto& [p, n] : regs) g_mtl->unregister_region(p, n);
    }
}

// =====================================================================================
// 5. Metal op timing vs context (informational; the report's perf expectations)
// =====================================================================================
static void test_metal_timing() {
    if (!g_mtl || g_quick) return;
    const ref::DsaDims d = LongFixture::dims();
    const Synth syn(d, 5);
    const int64_t NMAX = 131072;
    Pages keys(size_t(NMAX) * size_t(d.DI)), sc(size_t(NMAX) * 4);
    for (int64_t b0 = 0; b0 < NMAX; b0 += 8192) {   // encode in 8,192-row blocks (4 MB of raw keys at a time)
        std::vector<float> kr(size_t(8192) * size_t(d.DI)), k(size_t(d.HD)), v(size_t(d.HD));
        for (int64_t t = 0; t < 8192; ++t) syn.kv(b0 + t, k.data(), v.data(), &kr[size_t(t) * size_t(d.DI)]);
        g_cpu->dsa_indexer_k_append(d, 8192, kr.data(), syn.lnw.data(), syn.lnb.data(), 1e-6f, keys.p + size_t(b0) * size_t(d.DI),
                                    sc.as<float>() + b0);
    }
    g_mtl->register_region(keys.p, keys.n);
    g_mtl->register_region(sc.p, sc.n);
    const LongFixture& F = *g_fx;
    auto med = [](std::vector<double> x) { std::sort(x.begin(), x.end()); return x[x.size() / 2]; };
    std::printf("    %-8s %14s %14s %14s %14s   (us, median of 5, synchronous op incl. submit+wait)\n", "keys", "topk n=1",
                "topk n=64", "mqa n=1", "mqa n=64");
    std::vector<float> q, qi, wi;
    TopkTally far;   // exactness of the timed Metal selections at 32K / 128K keys (beyond the fixture)
    struct Kept { int64_t p0; int n; std::vector<float> qi, wi; std::vector<int32_t> idx; };
    std::vector<Kept> kept;   // checked after all timing, so no host work sits between timed ops
    for (int64_t N : {64, 512, 2048 + 1, 8192, 32768, 131072}) {   // 64 / 512: below the top-k (fixed cost vs per-key cost)
        double tk[2] = {0, 0}, tm[2] = {0, 0};
        for (int s = 0; s < 2; ++s) {
            const int n = s ? 64 : 1;
            const int64_t p0 = N - n;
            syn.queries(p0, n, q, qi, wi);
            std::vector<int32_t> idx(size_t(n) * size_t(d.topk));
            std::vector<double> a, b;
            for (int rep = 0; rep < 6; ++rep) {
                Clock::time_point t0 = Clock::now();
                g_mtl->dsa_indexer_topk(d, n, p0, qi.data(), wi.data(), keys.p, sc.as<float>(), idx.data());
                if (rep) a.push_back(ms_since(t0) * 1e3);
                if (N <= LongFixture::kN) {   // MQA cost depends on top-k only; KV rows exist up to 8,256
                    std::vector<float> o(size_t(n) * size_t(d.HQ) * size_t(d.HD));
                    t0 = Clock::now();
                    g_mtl->dsa_sparse_mqa(d, n, p0, q.data(), F.kp.p, F.vp.p, F.rb, idx.data(), o.data());
                    if (rep) b.push_back(ms_since(t0) * 1e3);
                }
            }
            tk[s] = med(a);
            tm[s] = b.empty() ? NAN : med(b);
            if (N > LongFixture::kN) kept.push_back(Kept{p0, n, qi, wi, idx});
        }
        std::printf("    %-8lld %14.0f %14.0f %14.0f %14.0f\n", (long long)N, tk[0], tk[1], tm[0], tm[1]);
    }
    for (const Kept& k : kept)   // rows 0, 9, .., 63: fp64 exact top-k of the same keys
        for (int r = 0; r < k.n; r += 9) {
            const std::vector<double> scores = ref_scores(d, k.qi.data() + size_t(r) * size_t(d.HI * d.DI),
                                                          k.wi.data() + size_t(r) * size_t(d.HI), keys.p, sc.as<float>(), k.p0 + r);
            tally_row(scores, exact_topk(scores, d.topk), k.idx.data() + size_t(r) * size_t(d.topk), d.topk, k.p0 + r, true, far);
        }
    CHECK(far.rows > 0 && far.bad == 0 && far.malformed == 0);
    std::printf("    timed selections at 32768 / 131072 keys vs fp64 exact top-2048: %d rows, exact %d, near-tie %d (worst gap %.1e), wrong %d\n",
                far.rows, far.exact, far.near_tie, far.worst_gap, far.bad);
    g_mtl->unregister_region(keys.p, keys.n);
    g_mtl->unregister_region(sc.p, sc.n);
}

// =====================================================================================
// 5b. Indexer routes + reusable scores scratch (perf-dsa-indexer round)
//   routes   the pre-round kernels (scalar scores, one-threadgroup top-k), the default routes
//            (simdgroup-matrix scores after the init probe, multi-threadgroup top-k at >= 16K
//            keys for <= 16 rows) and every route forced on with row-slab passes forced by a
//            1 MiB scores cap: the selections are BITWISE identical on every shape.
//   scratch  8 DSA "layers" of a 64-row prefill chunk queued in ONE deferred command buffer
//            (all inputs registered, as in NemoModel): selections == the synchronous pre-round
//            backend's, the scores live in one private buffer of one call's size, and the shared
//            staging buffer holds none of them (pre-round: 8 x 64 x keys x 4 B in staging).
// =====================================================================================
static void test_indexer_routes() {
    if (!g_mtl) return;
    const ref::DsaDims d = LongFixture::dims();
    const Synth syn(d, 11);
    const int64_t NMAX = g_quick ? 20480 : 131072;
    Pages keys(size_t(NMAX) * size_t(d.DI)), sc(size_t(NMAX) * 4);
    for (int64_t b0 = 0; b0 < NMAX; b0 += 4096) {
        std::vector<float> kr(size_t(4096) * size_t(d.DI)), k(size_t(d.HD)), v(size_t(d.HD));
        for (int64_t t = 0; t < 4096; ++t) syn.kv(b0 + t, k.data(), v.data(), &kr[size_t(t) * size_t(d.DI)]);
        g_cpu->dsa_indexer_k_append(d, 4096, kr.data(), syn.lnw.data(), syn.lnb.data(), 1e-6f, keys.p + size_t(b0) * size_t(d.DI),
                                    sc.as<float>() + b0);
    }
    BackendOptions o_ref, o_force;
    o_ref.dsa_scores_mma = 0;
    o_ref.dsa_topk_mt_min = 0;
    o_force.dsa_scores_mma = 1;
    o_force.dsa_topk_mt_min = 2049;
    o_force.dsa_scores_bytes = size_t(1) << 20;
    std::unique_ptr<Backend> bref = make_backend(BackendKind::Metal, o_ref), bforce = make_backend(BackendKind::Metal, o_force);
    Backend* bes[3] = {bref.get(), g_mtl.get(), bforce.get()};
    for (Backend* b : bes) { b->register_region(keys.p, keys.n); b->register_region(sc.p, sc.n); }
    const Backend::DsaIndexerInfo inf = g_mtl->dsa_indexer_info();
    std::printf("    default routes: scores on simdgroup matrices %s (init probe %s), multi-threadgroup top-k from %d keys\n",
                inf.scores_mma ? "on" : "off", inf.probe ? "ran" : "skipped", inf.topk_mt_min);
    CHECK(!bref->dsa_indexer_info().scores_mma && bforce->dsa_indexer_info().scores_mma);
    // 1. route equivalence
    std::vector<int64_t> Ns = {2049, 8192, 16384, 20480};
    if (!g_quick) Ns.insert(Ns.end(), {40000, 131072});
    int shapes = 0, same = 0;
    size_t rows_sel = 0;
    std::vector<float> q, qi, wi;
    for (int64_t N : Ns)
        for (int n : {1, 3, 16, 17, 32, 33, 64}) {
            if (N - n < 0) continue;
            const int64_t p0 = N - n;
            syn.queries(p0, n, q, qi, wi);
            std::vector<int32_t> r[3];
            for (int b = 0; b < 3; ++b) {
                r[b].assign(size_t(n) * size_t(d.topk), 7);
                bes[b]->dsa_indexer_topk(d, n, p0, qi.data(), wi.data(), keys.p, sc.as<float>(), r[b].data());
            }
            ++shapes;
            const bool ok = r[0] == r[1] && r[0] == r[2];
            same += ok;
            if (!ok) std::printf("    MISMATCH keys %lld n %d: default %s, forced %s\n", (long long)N, n, r[0] == r[1] ? "==" : "!=",
                                 r[0] == r[2] ? "==" : "!=");
            for (int i = 0; i < n; ++i) rows_sel += (p0 + i + 1 > d.topk);
        }
    CHECK(shapes > 0 && same == shapes);
    std::printf("    routes: %d/%d shapes (keys %lld..%lld x n 1..64, %zu selecting rows) bitwise identical: pre-round kernels == "
                "default == forced (mma + multi-threadgroup >= 2049 keys + 1 MiB passes)\n",
                same, shapes, (long long)Ns.front(), (long long)Ns.back(), rows_sel);
    // 2. 8 layers of one 64-row chunk in one deferred command buffer, inputs registered
    {
        const int L = 8, n = 64;
        const int64_t N = NMAX, p0 = N - n;
        const size_t qd = size_t(d.HI * d.DI), K = size_t(d.topk), ld = (size_t(N) + 3) & ~size_t(3);
        std::unique_ptr<Backend> be = make_backend(BackendKind::Metal, BackendOptions{});
        Pages qp(size_t(L) * size_t(n) * qd * 4), wp(size_t(L) * size_t(n) * size_t(d.HI) * 4), ip(size_t(L) * size_t(n) * K * 4);
        for (const Pages* pg : {&keys, &sc, &qp, &wp, &ip}) be->register_region(pg->p, pg->n);
        std::vector<std::vector<int32_t>> want(static_cast<size_t>(L));
        for (int l = 0; l < L; ++l) {   // layer l: the queries of positions shifted by l (different selections)
            syn.queries(p0 - l * 977, n, q, qi, wi);
            std::memcpy(qp.as<float>() + size_t(l) * size_t(n) * qd, qi.data(), qi.size() * 4);
            std::memcpy(wp.as<float>() + size_t(l) * size_t(n) * size_t(d.HI), wi.data(), wi.size() * 4);
            want[size_t(l)].assign(size_t(n) * K, 0);
            bref->dsa_indexer_topk(d, n, p0, qi.data(), wi.data(), keys.p, sc.as<float>(), want[size_t(l)].data());
        }
        be->set_deferred(true);
        for (int l = 0; l < L; ++l)
            be->dsa_indexer_topk(d, n, p0, qp.as<float>() + size_t(l) * size_t(n) * qd, wp.as<float>() + size_t(l) * size_t(n) * size_t(d.HI),
                                 keys.p, sc.as<float>(), ip.as<int32_t>() + size_t(l) * size_t(n) * K);
        const Backend::BatchStats bs0 = be->batch_stats();
        be->flush();
        const Backend::BatchStats bs1 = be->batch_stats();
        bool all = true;
        for (int l = 0; l < L; ++l)
            all = all && std::memcmp(want[size_t(l)].data(), ip.as<int32_t>() + size_t(l) * size_t(n) * K, size_t(n) * K * 4) == 0;
        const Backend::ScratchStats ss = be->scratch_stats();
        const size_t one = size_t(n) * ld * 4, pre = size_t(L) * one;
        CHECK(all);
        CHECK(bs1.command_buffers == bs0.command_buffers + 1);   // the 8 layers were queued, not flushed per op
        CHECK(ss.stage_peak < one && ss.dsa_scores >= one && ss.dsa_scores < 2 * one);
        std::printf("    deferred: %d layers x %d rows at %lld keys in 1 command buffer: selections == synchronous pre-round %s; "
                    "scores scratch %.1f MB private (one call: %.1f MB), staging peak %.1f MB (pre-round: %d x %.1f = %.1f MB staged)\n",
                    L, n, (long long)N, all ? "yes" : "NO", ss.dsa_scores / 1e6, one / 1e6, ss.stage_peak / 1e6, L, one / 1e6, pre / 1e6);
        be->set_deferred(false);
        for (const Pages* pg : {&keys, &sc, &qp, &wp, &ip}) be->unregister_region(pg->p, pg->n);
    }
    for (Backend* b : bes) { b->unregister_region(keys.p, keys.n); b->unregister_region(sc.p, sc.n); }
}

// =====================================================================================
// 6. CPU mini-model: a prompt 16x the top-k, bitwise == the independent RefModel
// =====================================================================================
static std::string write_model(const char* name, synth::MiniDims dd, uint64_t seed) {
    const std::string dir = g_dir + "/" + name;
    mkdir(dir.c_str(), 0755);
    synth::write_synth_model(dir, dd, seed);
    return dir;
}

static void test_model_cpu() {
    synth::MiniDims md;   // orchestrator mini dims (D 64, DSA 2 x 128, indexer 2 x 32)
    md.topk = 16;
    const std::string dir = write_model("lc_cpu", md, 1234);
    md.topk = 4096;       // same weights (top-k is not part of the random stream), selection off
    const std::string dir_all = write_model("lc_cpu_all", md, 1234);
    WeightStore ws(dir), ws_all(dir_all);
    const ModelParams p = ModelParams::load(dir + "/params.json"), p_all = ModelParams::load(dir_all + "/params.json");
    const LayerSchedule s = schedule_from_manifest(ManifestCensus::from_names([&] {
        std::vector<std::string> v;
        for (const auto& kv : ws.tensors()) v.push_back(kv.first);
        return v;
    }(), 72), p.dsa_sharing);
    const RefModel r{ws, p, s};
    const int V = p.vocab_size, T = g_quick ? 96 : 256, STEPS = 4;
    const std::vector<int32_t> prompt = make_prompt(T, 4242, V);
    CHECK(T > 4 * p.dsa.topk);
    // reference: full recompute per step (greedy)
    std::vector<int32_t> seq = prompt;
    std::vector<std::vector<float>> gold;
    const Clock::time_point tr0 = Clock::now();
    for (int i = 0; i <= STEPS; ++i) {
        const std::vector<float> lg = r.run(seq);
        gold.emplace_back(lg.end() - V, lg.end());
        seq.push_back(argmax(gold.back().data(), V));
    }
    const double ref_ms = ms_since(tr0);
    for (int chunk : {64, 7}) {
        EngineConfig cfg;
        cfg.n_slots = 1;
        cfg.capacity = T + STEPS + 8;
        cfg.prefill_chunk = chunk;
        cfg.arena_budget = 40ull * 16384;
        NemoModel m(ws, dir, p, cfg);
        const Clock::time_point t0 = Clock::now();
        std::vector<float> lg = m.prefill(prompt, 0);
        const double pf_ms = ms_since(t0);
        int same = std::memcmp(lg.data(), gold[0].data(), size_t(V) * 4) == 0;
        bool finite = std::all_of(lg.begin(), lg.end(), [](float x) { return std::isfinite(x); });
        for (int i = 1; i <= STEPS; ++i) {
            lg = m.decode_step(0, seq[size_t(T + i - 1)]);
            same += std::memcmp(lg.data(), gold[size_t(i)].data(), size_t(V) * 4) == 0;
            finite = finite && std::all_of(lg.begin(), lg.end(), [](float x) { return std::isfinite(x); });
        }
        CHECK(same == STEPS + 1 && finite);
        std::printf("    [cpu mini, top-k %d] prompt %d tok (chunk %2d) + %d decode steps: %d/%d logit vectors bitwise == RefModel;"
                    " prefill %.0f ms, KV %.2f MB + indexer %.2f MB reserved\n",
                    p.dsa.topk, T, chunk, STEPS, same, STEPS + 1, pf_ms, double(m.kv().reserved_bytes()) / 1e6,
                    double(m.indexer().reserved_bytes()) / 1e6);
    }
    // negative control: the same weights with top-k >= every context (no selection) give
    // different logits past the boundary, identical logits below it
    {
        EngineConfig cfg;
        cfg.n_slots = 1;
        cfg.capacity = T + 8;
        cfg.arena_budget = 40ull * 16384;
        NemoModel a(ws, dir, p, cfg), b(ws_all, dir_all, p_all, cfg);
        const std::vector<int32_t> shortp(prompt.begin(), prompt.begin() + 12);
        const bool short_same = a.prefill(shortp, 0) == b.prefill(shortp, 0);
        a.reset(0);
        b.reset(0);
        const std::vector<float> la = a.prefill(prompt, 0), lb = b.prefill(prompt, 0);
        const double l2 = cmp(la.data(), lb.data(), la.size()).l2;
        CHECK(short_same && l2 > 1e-3);
        std::printf("    control: same weights, top-k 4096 (no selection): 12-token prompt logits identical %s; %d-token prompt"
                    " logits rel-L2 %.2e apart (selection changes the model past the boundary)\n",
                    short_same ? "yes" : "NO", T, l2);
    }
    std::printf("    RefModel transcript (%d full recomputes) %.0f ms; process max RSS %.0f MB\n", STEPS + 1, ref_ms, max_rss_mb());
}

// =====================================================================================
// 7. Metal mini-model (real per-head dims): prompt 10x the top-k
// =====================================================================================
// Metal for every op; additionally runs the CPU top-k / sparse MQA on the SAME inputs at
// every DSA call of the forward and records the agreement (Metal's results are kept).
// Synchronous (set_deferred is not forwarded), so every input is host-visible.
class DsaWitness final : public Backend {
public:
    std::unique_ptr<Backend> mtl = make_backend(BackendKind::Metal, BackendOptions{}), cpu = make_cpu_backend();
    TopkTally topk;
    Err mqa;
    int topk_calls = 0, mqa_calls = 0;
    BackendKind kind() const override { return BackendKind::Metal; }
    void register_region(const void* b, size_t l) override { mtl->register_region(b, l); }
    void unregister_region(const void* b, size_t l) override { mtl->unregister_region(b, l); }
    void check_dims(const ref::GdpDims& g, const ref::DsaDims& d) const override { mtl->check_dims(g, d); }
    int expert_batch() const override { return mtl->expert_batch(); }
    void matmul(const ref::DenseW& W, const float* X, int n, float* Y) override { mtl->matmul(W, X, n, Y); }
    void gdp_mixer(const ref::GdpDims& d, const ref::GdpParams& p, int n, const GdpProj& in, ref::GdpState s, float* y) override {
        mtl->gdp_mixer(d, p, n, in, s, y);
    }
    void dsa_kv_append(const ref::DsaDims& d, int n, const float* k, const float* v, uint8_t* kr, uint8_t* vr, size_t rb,
                       float f) override {
        mtl->dsa_kv_append(d, n, k, v, kr, vr, rb, f);
    }
    void dsa_indexer_k_append(const ref::DsaDims& d, int n, const float* kr, const float* w, const float* b, float e,
                              uint8_t* k, float* s) override {
        mtl->dsa_indexer_k_append(d, n, kr, w, b, e, k, s);
    }
    void dsa_indexer_topk(const ref::DsaDims& d, int n, int64_t p0, const float* q, const float* w, const uint8_t* k,
                          const float* s, int32_t* idx) override {
        mtl->dsa_indexer_topk(d, n, p0, q, w, k, s, idx);
        ++topk_calls;
        for (int r = 0; r < n; ++r) {   // every row vs the exact selection (fp64 scores of these key rows)
            const int64_t t = p0 + r;
            const std::vector<double> sc = ref_scores(d, q + size_t(r) * size_t(d.HI * d.DI), w + size_t(r) * size_t(d.HI), k, s, t);
            tally_row(sc, exact_topk(sc, d.topk), idx + size_t(r) * size_t(d.topk), d.topk, t, true, topk);
        }
    }
    void dsa_sparse_mqa(const ref::DsaDims& d, int n, int64_t p0, const float* q, const uint8_t* k, const uint8_t* v,
                        size_t rb, const int32_t* idx, float* out) override {
        std::vector<float> oc(size_t(n) * size_t(d.HQ) * size_t(d.HD));
        cpu->dsa_sparse_mqa(d, n, p0, q, k, v, rb, idx, oc.data());
        mtl->dsa_sparse_mqa(d, n, p0, q, k, v, rb, idx, out);
        ++mqa_calls;
        mqa.merge(cmp(out, oc.data(), oc.size()));
    }
    void experts(const ExpertShape& s, const ExpertCall* c, int nc) override { mtl->experts(s, c, nc); }
};

// Forwards EVERY Backend op to `in` (set_deferred is not forwarded: synchronous, so each op's
// output is host-visible when it returns) and records the top-k of every dsa_indexer_topk
// call and the K/V plane bytes of every dsa_kv_append, or replays a recorded transcript of
// either in place of its own results (the op still runs first).
class TopkTap final : public Backend {
public:
    std::unique_ptr<Backend> in;
    std::vector<std::vector<int32_t>> rec;
    std::vector<std::vector<uint8_t>> kvrec;
    const std::vector<std::vector<int32_t>>* replay = nullptr;
    const std::vector<std::vector<uint8_t>>* kvreplay = nullptr;
    size_t calls = 0, kvcalls = 0, replay_mismatch = 0;
    explicit TopkTap(std::unique_ptr<Backend> b) : in(std::move(b)) {}
    BackendKind kind() const override { return in->kind(); }
    void register_region(const void* b, size_t l) override { in->register_region(b, l); }
    void unregister_region(const void* b, size_t l) override { in->unregister_region(b, l); }
    void register_const(const void* p, size_t l) override { in->register_const(p, l); }
    std::vector<Residency> make_resident(const void* only) override { return in->make_resident(only); }
    uint64_t submit() override { return in->submit(); }
    void wait(uint64_t t) override { in->wait(t); }
    BatchStats batch_stats() const override { return in->batch_stats(); }
    bool device_timing() const override { return in->device_timing(); }
    void set_op_timing(bool on) override { in->set_op_timing(on); }
    uint64_t op_seq() const override { return in->op_seq(); }
    void take_op_times(std::vector<OpTime>& o) override { in->take_op_times(o); }
    void check_dims(const ref::GdpDims& g, const ref::DsaDims& d) const override { in->check_dims(g, d); }
    int expert_batch() const override { return in->expert_batch(); }
    void matmul(const ref::DenseW& W, const float* X, int n, float* Y) override { in->matmul(W, X, n, Y); }
    void matmul_group(const ref::DenseW* const* Ws, float* const* Ys, int k, const float* X, int n) override {
        in->matmul_group(Ws, Ys, k, X, n);
    }
    void matmul_ep(const ref::DenseW& W, const float* X, int n, float* Y, const MatmulEpilogue& ep) override {
        in->matmul_ep(W, X, n, Y, ep);
    }
    void gdp_mixer(const ref::GdpDims& d, const ref::GdpParams& p, int n, const GdpProj& g, ref::GdpState st, float* y) override {
        in->gdp_mixer(d, p, n, g, st, y);
    }
    void dsa_kv_append(const ref::DsaDims& d, int n, const float* k, const float* v, uint8_t* kr, uint8_t* vr, size_t rb,
                       float f) override {
        in->dsa_kv_append(d, n, k, v, kr, vr, rb, f);
        const size_t row = size_t(d.kv_plane_row_bytes());
        if (kvreplay) {
            const std::vector<uint8_t>* r = kvcalls < kvreplay->size() ? &(*kvreplay)[kvcalls] : nullptr;
            if (r && r->size() == 2 * size_t(n) * row) {
                for (int i = 0; i < n; ++i) {
                    std::memcpy(kr + size_t(i) * rb, r->data() + size_t(i) * row, row);
                    std::memcpy(vr + size_t(i) * rb, r->data() + (size_t(n) + size_t(i)) * row, row);
                }
            } else {
                ++replay_mismatch;
            }
        } else {
            std::vector<uint8_t> r(2 * size_t(n) * row);
            for (int i = 0; i < n; ++i) {
                std::memcpy(r.data() + size_t(i) * row, kr + size_t(i) * rb, row);
                std::memcpy(r.data() + (size_t(n) + size_t(i)) * row, vr + size_t(i) * rb, row);
            }
            kvrec.push_back(std::move(r));
        }
        ++kvcalls;
    }
    void dsa_indexer_k_append(const ref::DsaDims& d, int n, const float* kr, const float* w, const float* b, float e,
                              uint8_t* k, float* s) override {
        in->dsa_indexer_k_append(d, n, kr, w, b, e, k, s);
    }
    void dsa_indexer_topk(const ref::DsaDims& d, int n, int64_t p0, const float* q, const float* w, const uint8_t* k,
                          const float* s, int32_t* idx) override {
        in->dsa_indexer_topk(d, n, p0, q, w, k, s, idx);
        const size_t cnt = size_t(n) * size_t(d.topk);
        if (replay) {
            if (calls < replay->size() && (*replay)[calls].size() == cnt) std::copy((*replay)[calls].begin(), (*replay)[calls].end(), idx);
            else ++replay_mismatch;
        } else {
            rec.emplace_back(idx, idx + cnt);
        }
        ++calls;
    }
    void dsa_sparse_mqa(const ref::DsaDims& d, int n, int64_t p0, const float* q, const uint8_t* k, const uint8_t* v,
                        size_t rb, const int32_t* idx, float* out) override {
        in->dsa_sparse_mqa(d, n, p0, q, k, v, rb, idx, out);
    }
    void experts(const ExpertShape& sh, const ExpertCall* c, int nc) override { in->experts(sh, c, nc); }
    void wide_read_norm(int n, int S, int D, const float* st, const float* lg, const float* nw, float eps, float* out) override {
        in->wide_read_norm(n, S, D, st, lg, nw, eps, out);
    }
    void wide_read_norm2(int n, int S, int D, const float* st, float eps, const float* la, const float* na, float* oa,
                         const float* lb, const float* nb, float* ob) override {
        in->wide_read_norm2(n, S, D, st, eps, la, na, oa, lb, nb, ob);
    }
    void wide_write(int n, int S, int D, float* st, const float* wl, const float* rl, float mf, const float* u) override {
        in->wide_write(n, S, D, st, wl, rl, mf, u);
    }
    void rmsnorm(int n, int D, const float* x, const float* w, float eps, float* out) override { in->rmsnorm(n, D, x, w, eps, out); }
    void layer_norm(int n, int D, const float* x, const float* w, const float* b, float eps, float* out) override {
        in->layer_norm(n, D, x, w, b, eps, out);
    }
    void ffn_act(size_t c, float cl, float* h) override { in->ffn_act(c, cl, h); }
    void add(size_t c, const float* a, const float* b, float* out) override { in->add(c, a, b, out); }
    void moe_combine(int n, int L, int nc, const int32_t* tok, const float* wt, const float* ys, float* r) override {
        in->moe_combine(n, L, nc, tok, wt, ys, r);
    }
    void copy(void* dst, const void* src, size_t bytes) override { in->copy(dst, src, bytes); }
    void rope_pairs(int n, int h, int hd, const float* cs, float* q, float* k) override { in->rope_pairs(n, h, hd, cs, q, k); }
    void attention(int nq, int nk, int h, int hd, float sc, const float* q, const float* k, const float* v, float* out) override {
        in->attention(nq, nk, h, hd, sc, q, k, v, out);
    }
    void silu_mul(size_t c, const float* g, const float* u, float* out) override { in->silu_mul(c, g, u, out); }
    void gelu_tanh(size_t c, float* x) override { in->gelu_tanh(c, x); }
    int sw_dense_min() const override { return in->sw_dense_min(); }
    void set_sw_dense_min(int n) override { in->set_sw_dense_min(n); }
    int mma_dense_min() const override { return in->mma_dense_min(); }
    int mma_dense_small() const override { return in->mma_dense_small(); }
    int mma_experts_min() const override { return in->mma_experts_min(); }
};

static void test_model_metal() {
    if (!g_mtl) return;
    synth::MiniDims md;   // tests/test_metal_equiv.cpp metal_dims(conditioned): real per-head dims
    md.D = 64; md.V = 2048; md.hidden_dim = 96; md.S = 3;
    md.gH = 2; md.gDK = 128; md.gDV = 16; md.gNH = 3; md.gK = 4;
    md.HQ = 16; md.HD = 256; md.HI = 4; md.DI = 128; md.topk = 64;
    md.E = 16; md.topk_e = 4; md.latent = 32; md.ehidden = 64;
    md.out_gain = 0.01f; md.max_forget = 0.f;
    const std::string dir = write_model("lc_metal", md, 4321);
    WeightStore ws(dir);
    const ModelParams p = ModelParams::load(dir + "/params.json");
    const int V = p.vocab_size, T = g_quick ? 192 : 640, STEPS = 6;
    const std::vector<int32_t> prompt = make_prompt(T, 777, V);
    auto cfg_of = [&](BackendKind k, int chunk) {
        EngineConfig c;
        c.n_slots = 1;
        c.capacity = T + STEPS + 8;
        c.prefill_chunk = chunk;
        c.arena_budget = 48ull * 16384;
        c.backend = k;
        return c;
    };
    struct Run { std::vector<std::vector<float>> lg; double prefill_ms = 0, decode_ms = 0; };
    auto run = [&](NemoModel& m, const std::vector<int32_t>* force) {
        Run o;
        Clock::time_point t0 = Clock::now();
        o.lg.push_back(m.prefill(prompt, 0));
        o.prefill_ms = ms_since(t0);
        t0 = Clock::now();
        for (int i = 0; i < STEPS; ++i)
            o.lg.push_back(m.decode_step(0, force ? (*force)[size_t(i)] : argmax(o.lg.back().data(), V)));
        o.decode_ms = ms_since(t0);
        return o;
    };
    NemoModel cpu(ws, dir, p, cfg_of(BackendKind::Cpu, 64));
    const Run rc = run(cpu, nullptr);
    std::vector<int32_t> forced;
    for (int i = 0; i < STEPS; ++i) forced.push_back(argmax(rc.lg[size_t(i)].data(), V));
    NemoModel m64(ws, dir, p, cfg_of(BackendKind::Metal, 64));
    const Run r64 = run(m64, &forced);
    Err e;
    int agree = 0;
    bool finite = true;
    for (size_t i = 0; i < rc.lg.size(); ++i) {
        e.merge(cmp(r64.lg[i].data(), rc.lg[i].data(), size_t(V)));
        agree += argmax(r64.lg[i].data(), V) == argmax(rc.lg[i].data(), V);
        finite = finite && std::all_of(r64.lg[i].begin(), r64.lg[i].end(), [](float x) { return std::isfinite(x); });
    }
    // chunk invariance on Metal (a token's result never depends on its chunk-mates)
    NemoModel m40(ws, dir, p, cfg_of(BackendKind::Metal, 40));
    const Run r40 = run(m40, &forced);
    bool chunk_same = true;
    for (size_t i = 0; i < r40.lg.size(); ++i) chunk_same = chunk_same && r40.lg[i] == r64.lg[i];
    // per-op witness inside the real forward
    DsaWitness* w = nullptr;
    EngineConfig cw = cfg_of(BackendKind::Metal, 64);
    cw.backend_factory = [&w] {
        auto b = std::make_unique<DsaWitness>();
        w = b.get();
        return std::unique_ptr<Backend>(std::move(b));
    };
    NemoModel mw(ws, dir, p, cw);
    run(mw, &forced);
    // control: the same weights with the real top-k 2048 > every context here (no selection):
    // how far Metal and CPU drift through the non-DSA ops alone on this prompt
    md.topk = 2048;
    const std::string dir_all = write_model("lc_metal_all", md, 4321);
    WeightStore ws_all(dir_all);
    const ModelParams p_all = ModelParams::load(dir_all + "/params.json");
    Err e_all;
    int agree_all = 0;
    bool sel_differs = false;
    {
        NemoModel ca(ws_all, dir_all, p_all, cfg_of(BackendKind::Cpu, 64));
        const Run rca = run(ca, &forced);
        NemoModel ma(ws_all, dir_all, p_all, cfg_of(BackendKind::Metal, 64));
        const Run rma = run(ma, &forced);
        for (size_t i = 0; i < rca.lg.size(); ++i) {
            e_all.merge(cmp(rma.lg[i].data(), rca.lg[i].data(), size_t(V)));
            agree_all += argmax(rma.lg[i].data(), V) == argmax(rca.lg[i].data(), V);
        }
        sel_differs = cmp(rca.lg.back().data(), rc.lg.back().data(), size_t(V)).l2 > 1e-3;   // selection is in effect
    }
    // attribution: record the selections of the CPU forward and of the Metal forward (taps,
    // which must be transparent), then run Metal with the CPU's selections replayed: if the
    // Metal-vs-CPU drift then falls to the no-selection control, every bit of the excess is
    // selection flips (near-ties resolved differently on slightly different inputs), not a
    // kernel error.
    auto tapped = [&](BackendKind k, TopkTap** out, const std::vector<std::vector<int32_t>>* rp,
                      const std::vector<std::vector<uint8_t>>* kvrp = nullptr) {
        EngineConfig c = cfg_of(k, 64);
        c.backend_factory = [k, out, rp, kvrp] {
            auto b = std::make_unique<TopkTap>(k == BackendKind::Cpu ? make_cpu_backend() : make_backend(BackendKind::Metal, BackendOptions{}));
            b->replay = rp;
            b->kvreplay = kvrp;
            *out = b.get();
            return std::unique_ptr<Backend>(std::move(b));
        };
        return c;
    };
    TopkTap *tc = nullptr, *tm = nullptr, *tr = nullptr;
    NemoModel mtc(ws, dir, p, tapped(BackendKind::Cpu, &tc, nullptr));
    const Run rtc = run(mtc, &forced);
    NemoModel mtm(ws, dir, p, tapped(BackendKind::Metal, &tm, nullptr));
    const Run rtm = run(mtm, &forced);
    bool tap_cpu_same = true, tap_mtl_same = true;
    for (size_t i = 0; i < rc.lg.size(); ++i) {
        tap_cpu_same = tap_cpu_same && rtc.lg[i] == rc.lg[i];
        tap_mtl_same = tap_mtl_same && rtm.lg[i] == r64.lg[i];
    }
    size_t rows = 0, rows_diff = 0, keys_diff = 0;
    const int K = p.dsa.topk;
    if (tc && tm && tc->rec.size() == tm->rec.size()) {
        for (size_t c = 0; c < tc->rec.size(); ++c) {
            const std::vector<int32_t>&a = tc->rec[c], &b = tm->rec[c];
            for (size_t r = 0; r * size_t(K) < a.size() && a.size() == b.size(); ++r) {
                std::vector<int32_t> ra(a.begin() + long(r * size_t(K)), a.begin() + long((r + 1) * size_t(K)));
                std::vector<int32_t> rb2(b.begin() + long(r * size_t(K)), b.begin() + long((r + 1) * size_t(K)));
                std::vector<int32_t> inter;
                std::set_intersection(ra.begin(), ra.end(), rb2.begin(), rb2.end(), std::back_inserter(inter));
                ++rows;
                rows_diff += inter.size() != ra.size();
                keys_diff += ra.size() - inter.size();
            }
        }
    }
    size_t kv_bytes = 0, kv_diff = 0;   // fp8 K/V plane bytes the two forwards encode differently
    if (tc && tm && tc->kvrec.size() == tm->kvrec.size())
        for (size_t c = 0; c < tc->kvrec.size(); ++c)
            for (size_t i = 0; i < tc->kvrec[c].size() && tc->kvrec[c].size() == tm->kvrec[c].size(); ++i) {
                ++kv_bytes;
                kv_diff += tc->kvrec[c][i] != tm->kvrec[c][i];
            }
    NemoModel mtr(ws, dir, p, tapped(BackendKind::Metal, &tr, tc ? &tc->rec : nullptr));
    const Run rtr = run(mtr, &forced);
    TopkTap* tr2 = nullptr;
    NemoModel mtr2(ws, dir, p, tapped(BackendKind::Metal, &tr2, tc ? &tc->rec : nullptr, tc ? &tc->kvrec : nullptr));
    const Run rtr2 = run(mtr2, &forced);
    Err e_rep, e_rep2;
    for (size_t i = 0; i < rc.lg.size(); ++i) {
        e_rep.merge(cmp(rtr.lg[i].data(), rc.lg[i].data(), size_t(V)));
        e_rep2.merge(cmp(rtr2.lg[i].data(), rc.lg[i].data(), size_t(V)));
    }
    CHECK(finite && agree == int(rc.lg.size()) && sel_differs && e.l2 < 1e-2);
    CHECK(tap_cpu_same && tap_mtl_same && tc && tm && tc->rec.size() == tm->rec.size() && tr && tr->replay_mismatch == 0 &&
          tr2 && tr2->replay_mismatch == 0 && kv_bytes > 0);
    // with the CPU's selections and fp8 K/V codes, Metal == CPU to the no-selection level: the
    // excess drift is discrete rounding (near-tie selections, fp8 code flips), not a kernel error
    CHECK(e_rep.l2 < e.l2 && e_rep2.l2 < std::max(3.0 * e_all.l2, 1e-6));
    CHECK(chunk_same);
    CHECK(w && w->topk.rows > 0 && w->topk.bad == 0 && w->topk.malformed == 0 && w->topk.selecting > 0);
    CHECK(w && w->mqa.max_rel < kTolOp);
    std::printf("    [metal mini, real head dims, top-k %d] prompt %d tok + %d decode steps (teacher-forced on the CPU transcript):\n",
                p.dsa.topk, T, STEPS);
    std::printf("      metal vs cpu logits: rel-L2 %.2e, max elementwise rel %.2e, argmax %d/%zu, finite %s\n", e.l2, e.max_rel,
                agree, rc.lg.size(), finite ? "yes" : "NO");
    std::printf("      control, same weights with top-k 2048 (no selection at this length): metal vs cpu rel-L2 %.2e, max rel %.2e,"
                " argmax %d/%zu -> with selection the drift is x%.1f larger; selection in effect: %s\n",
                e_all.l2, e_all.max_rel, agree_all, rc.lg.size(), e.l2 / std::max(e_all.l2, 1e-30), sel_differs ? "yes" : "NO");
    std::printf("      attribution (taps transparent: cpu %s, metal %s): the cpu and metal forwards select differently in %zu of %zu"
                " rows (%zu of %zu keys) and encode %zu of %zu fp8 K/V plane bytes differently\n",
                tap_cpu_same ? "yes" : "NO", tap_mtl_same ? "yes" : "NO", rows_diff, rows, keys_diff, rows * size_t(K), kv_diff, kv_bytes);
    std::printf("      metal with the cpu's selections replayed: rel-L2 %.2e vs cpu; + the cpu's K/V plane bytes replayed: %.2e"
                " (no-selection control %.2e)\n", e_rep.l2, e_rep2.l2, e_all.l2);
    std::printf("      metal chunk 40 == chunk 64: %s (bitwise, every logit)\n", chunk_same ? "yes" : "NO");
    if (w)
        std::printf("      in-forward witness: %d top-k calls / %d rows (%d past the boundary): exact %d, near-tie %d (worst gap %.1e),"
                    " wrong %d; %d MQA calls vs cpu op max rel %.1e\n",
                    w->topk_calls, w->topk.rows, w->topk.selecting, w->topk.exact, w->topk.near_tie, w->topk.worst_gap,
                    w->topk.bad, w->mqa_calls, w->mqa.max_rel);
    std::printf("      time: cpu prefill %.0f ms / decode %.0f ms; metal(chunk 64) prefill %.0f ms / decode %.0f ms (%.1f ms/step);"
                " KV %.2f MB + indexer %.2f MB reserved; process max RSS %.0f MB\n",
                rc.prefill_ms, rc.decode_ms, r64.prefill_ms, r64.decode_ms, r64.decode_ms / STEPS,
                double(m64.kv().reserved_bytes()) / 1e6, double(m64.indexer().reserved_bytes()) / 1e6, max_rss_mb());
}

// =====================================================================================
int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_longctx <scratch dir> [--quick] [--no-metal]\n");
        return 2;
    }
    g_dir = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--quick") g_quick = true;
        else if (a == "--no-metal") g_metal = false;
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    mkdir(g_dir.c_str(), 0755);
    for (const char* e : {"NEMO_DSA_SCORES_MMA", "NEMO_DSA_TOPK_MT_MIN", "NEMO_DSA_TOPK_MT_SEG"}) unsetenv(e);   // explicit options
    g_cpu = make_cpu_backend();
    if (g_metal) {
        try {
            g_mtl = make_backend(BackendKind::Metal, BackendOptions{});
        } catch (const std::exception& ex) {
            std::printf("metal backend unavailable (%s): CPU sections only\n", ex.what());
        }
    }
    struct T { const char* name; void (*fn)(); };
    const T tests[] = {
        {"top-k selection across the 2048-key boundary (real dims)", test_topk_boundary},
        {"top-k ties at the 2048th slot (relu zeros, duplicate keys)", test_topk_ties},
        {"sparse MQA over the selected keys vs independent reference", test_sparse_mqa},
        {"DSA layer pipeline: KVCache + IndexerCache, chunked prefill + decode", test_layer_pipeline},
        {"Metal DSA op timing vs context (informational)", test_metal_timing},
        {"indexer routes (bitwise) + reusable scores scratch under deferred prefill", test_indexer_routes},
        {"CPU mini-model: long prompt == RefModel (bitwise)", test_model_cpu},
        {"Metal mini-model (real head dims): long prompt", test_model_metal},
    };
    int passed = 0, n = 0;
    const Clock::time_point t_all = Clock::now();
    for (const T& t : tests) {
        if (!g_fx && (t.fn == test_topk_boundary)) {
            std::printf("== fixture: %lld synthetic positions (real dims), CPU-encoded keys + KV%s\n", (long long)LongFixture::kN,
                        g_mtl ? " (+ Metal append check)" : "");
            g_fx = new LongFixture();
        }
        const int f0 = g_failed;
        const Clock::time_point t0 = Clock::now();
        std::printf("== %s\n", t.name);
        std::fflush(stdout);
        try {
            t.fn();
        } catch (const std::exception& ex) {
            ++g_failed;
            std::printf("    EXCEPTION: %s\n", ex.what());
        }
        const bool ok = g_failed == f0;
        passed += ok;
        ++n;
        std::printf("[%s] %-66s %9.0f ms\n", ok ? "PASS" : "FAIL", t.name, ms_since(t0));
        std::fflush(stdout);
    }
    delete g_fx;
    g_fx = nullptr;
    std::printf("%d/%d tests passed, %d checks, %d failed (%.1f s, max RSS %.0f MB)%s\n", passed, n, g_checks, g_failed,
                ms_since(t_all) / 1e3, max_rss_mb(), g_quick ? " [quick]" : "");
    g_mtl.reset();
    return g_failed ? 1 : 0;
}
