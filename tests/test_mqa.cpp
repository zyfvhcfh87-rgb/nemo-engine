// Split-K sparse MQA round (REPORT-mqa.md): the Metal dsa_sparse_mqa split-K path
// (BackendOptions::mqa_split_keys / mqa_split_min, dsa_sparse_mqa_mma grid (nsplit, T) +
// dsa_mqa_merge) against an independent fp64 reference, its bitwise properties, and the
// mini-model forward with the split forced on.
//
// SYNTHETIC tensors / mini-models only. Nothing here opens weights/**, a real tekken.json,
// params.json or manifest.json, or ~/Downloads/**. Largest buffers: 8,256 K/V plane rows
// (2 x 2.2 MB) and the mini-model files under <scratch dir>.
//
//   1. op vs fp64          top-k {1, 17, 1000, 2048} x n {1, 2, 7, 64} x key counts {1, topk-1,
//                          topk, topk+1, 4 topk+3} x split configs (off, the default, nsplit 16
//                          always, nsplit 64 with 32-key splits, 1-key splits = more splits than
//                          keys): max rel (floor 1e-2 max|ref|) < kTolOp; + -1 holes / > t
//                          entries / a whole split of invalid slots; + peaked softmax (|logit|
//                          ~ 40, large lse values)
//   2. single-split identity  queries with <= split_min keys are BITWISE the split-off kernel,
//                          also inside a chunk whose later queries split (merge path); the
//                          split queries differ from it (the split is in effect) within kTolOp
//   3. chunk invariance    positions computed as 1 call of n, n calls of 1, 48 + 16, 7-chunks,
//                          a 200-query call (several partial-buffer passes), and deferred
//                          (several calls in one command buffer sharing the partial buffer):
//                          BITWISE equal. Negative control: an n-dependent split layout (a chunk
//                          with nsplit 16, decode with nsplit 32) is caught by the same check
//   4. dispatch count      short context: 1 dispatch per op (the pre-round path); split: 2
//   5. mini-model          real head dims, top-k 64, split forced (16-key splits): Metal chunk
//                          64 == chunk 40 == chunk 1 and a 3-token forward == 3 decode steps
//                          (bitwise); vs split off within tolerance, not bitwise; vs CPU as close
//                          as split off; split_min >= top-k == split off bitwise
//
// usage: test_mqa <scratch dir> [--quick]
#include <sys/resource.h>
#include <sys/stat.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <string>

#include "core/model.hpp"
#include "core/weights.hpp"
#include "mqa_common.hpp"
#include "orch_synth.hpp"

using namespace nemo;
using namespace mqa;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                                    \
    do {                                                                                                            \
        ++g_checks;                                                                                                 \
        if (!(c)) { ++g_failed; std::fprintf(stderr, "    CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); }     \
    } while (0)

static std::string g_dir;
static bool g_quick = false;
static std::unique_ptr<Backend> g_cpu;

// Op tolerance shared with tests/test_metal_equiv.cpp / test_longctx.cpp (kTolOp).
constexpr double kTolOp = 5e-4;
constexpr int64_t kRows = 8256;

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// =====================================================================================
// Fixture: K/V planes (registered with every Metal backend) + one Metal backend per split
// config, created once.
// =====================================================================================
struct Cfg { const char* name; int keys, min; };
static const Cfg kOff{"off", 0, 0};
static const Cfg kCfgs[] = {
    kOff,
    {"default", BackendOptions{}.mqa_split_keys, BackendOptions{}.mqa_split_min},
    {"ns16 always (128, 0)", 128, 0},
    {"ns64 (32, 0)", 32, 0},
    {"1-key splits (1, 0)", 1, 0},
};

struct Fixture {
    ref::DsaDims d;
    size_t rb, qd;
    Pages kp, vp, kp2, vp2;   // kp2/vp2: K scaled x4 (peaked softmax)
    std::map<std::string, std::unique_ptr<Backend>> be;
    Fixture() : rb(size_t(ref::DsaDims{}.kv_plane_row_bytes())), qd(16 * 256), kp(size_t(kRows) * rb), vp(size_t(kRows) * rb),
                kp2(size_t(kRows) * rb), vp2(size_t(kRows) * rb) {
        fill_planes(*g_cpu, d, kRows, kp.p, vp.p, 101);
        fill_planes(*g_cpu, d, kRows, kp2.p, vp2.p, 202, 4.f);
    }
    Backend& get(const Cfg& c) {
        const std::string k = std::to_string(c.keys) + "/" + std::to_string(c.min);
        auto it = be.find(k);
        if (it != be.end()) return *it->second;
        auto b = make_backend(BackendKind::Metal, split_opts(c.keys, c.min));
        for (const Pages* pg : {&kp, &vp, &kp2, &vp2}) b->register_region(pg->p, pg->n);
        return *(be[k] = std::move(b));
    }
    ~Fixture() {
        for (auto& [k, b] : be)
            for (const Pages* pg : {&kp, &vp, &kp2, &vp2}) b->unregister_region(pg->p, pg->n);
    }
};
static Fixture* g_fx = nullptr;

static std::vector<float> rand_q(int n, uint64_t seed, float s) {
    Gauss g(seed);
    std::vector<float> q(size_t(n) * 16 * 256);
    for (float& x : q) x = s * g();
    return q;
}
static std::vector<int32_t> rand_idx(int topk, int64_t p0, int n, uint64_t seed) {
    Rng r(seed);
    std::vector<int32_t> idx(size_t(n) * size_t(topk));
    for (int i = 0; i < n; ++i) select_row(p0 + i, topk, r, &idx[size_t(i) * size_t(topk)]);
    return idx;
}
static std::vector<float> run(Backend& be, const ref::DsaDims& d, int n, int64_t p0, const std::vector<float>& q,
                              const std::vector<int32_t>& idx, bool peaked = false) {
    const Fixture& F = *g_fx;
    std::vector<float> o(size_t(n) * F.qd, NAN);
    be.dsa_sparse_mqa(d, n, p0, q.data(), peaked ? F.kp2.p : F.kp.p, peaked ? F.vp2.p : F.vp.p, F.rb, idx.data(), o.data());
    return o;
}
static Err vs_ref(const ref::DsaDims& d, int n, int64_t p0, const std::vector<float>& q, const std::vector<int32_t>& idx,
                  const std::vector<float>& o, bool peaked, std::vector<std::vector<double>>* cache) {
    const Fixture& F = *g_fx;
    Err e;
    if (cache && cache->empty()) cache->resize(size_t(n));
    for (int r = 0; r < n; ++r) {
        std::vector<double> local;
        std::vector<double>& rv = cache ? (*cache)[size_t(r)] : local;
        if (rv.empty())
            ref_mqa(d, &q[size_t(r) * F.qd], peaked ? F.kp2.p : F.kp.p, peaked ? F.vp2.p : F.vp.p, F.rb,
                    &idx[size_t(r) * size_t(d.topk)], p0 + r, rv);
        e.merge(cmp(&o[size_t(r) * F.qd], rv.data(), F.qd));
    }
    return e;
}
static bool rows_equal(const std::vector<float>& a, size_t ra, const std::vector<float>& b, size_t rb_, size_t qd) {
    return std::memcmp(&a[ra * qd], &b[rb_ * qd], qd * 4) == 0;
}

// =====================================================================================
// 1. op vs fp64 reference
// =====================================================================================
static void test_op_vs_ref() {
    Fixture& F = *g_fx;
    std::map<std::string, Err> worst;
    int calls = 0;
    for (int topk : {1, 17, 1000, 2048}) {
        ref::DsaDims d = F.d;
        d.topk = topk;
        std::vector<int64_t> counts = {1, topk - 1, topk, topk + 1, 4 * int64_t(topk) + 3};
        if (topk == 2048) counts.push_back(1040);   // straddles the default split_min (1024) in a 64-chunk
        for (int n : {1, 2, 7, 64}) {
            if (g_quick && n == 64 && topk >= 1000) continue;
            for (int64_t c : counts) {
                const int64_t p0 = c - n;   // the last query sees c keys
                if (p0 < 0 || c > kRows) continue;
                const std::vector<float> q = rand_q(n, uint64_t(topk * 131 + n * 7 + c), 0.5f);
                const std::vector<int32_t> idx = rand_idx(topk, p0, n, uint64_t(c * 3 + n));
                std::vector<std::vector<double>> refc;
                for (const Cfg& cf : kCfgs) {
                    const std::vector<float> o = run(F.get(cf), d, n, p0, q, idx);
                    worst[cf.name].merge(vs_ref(d, n, p0, q, idx, o, false, &refc));
                    ++calls;
                }
            }
        }
    }
    // -1 holes, out-of-range (> t) entries, and one whole 128-slot split of invalid slots
    {
        ref::DsaDims d = F.d;
        const int n = 7;
        const int64_t p0 = 6000;
        const std::vector<float> q = rand_q(n, 99, 0.5f);
        std::vector<int32_t> idx = rand_idx(2048, p0, n, 98);
        for (int r = 0; r < n; ++r) {
            int32_t* row = &idx[size_t(r) * 2048];
            for (int j = 3; j < 2048; j += 7) row[j] = -1;
            for (int j = 5; j < 2048; j += 11) row[j] = int32_t(p0 + r + 1 + j);   // beyond the causal limit
            for (int j = 128; j < 256; ++j) row[j] = -1;                             // split 1 of nsplit 16: no valid slot
        }
        std::vector<std::vector<double>> refc;
        for (const Cfg& cf : kCfgs) {
            const std::vector<float> o = run(F.get(cf), d, n, p0, q, idx);
            const Err e = vs_ref(d, n, p0, q, idx, o, false, &refc);
            worst[std::string(cf.name)].merge(e);
            worst["holes"].merge(e);
        }
    }
    // peaked softmax: K x4, q x6 -> |logit| up to ~40 (log2 units ~60): large lse values
    double peak_logit = 0;
    {
        ref::DsaDims d = F.d;
        const int n = 7;
        const int64_t p0 = 5000;
        const std::vector<float> q = rand_q(n, 77, 3.0f);
        const std::vector<int32_t> idx = rand_idx(2048, p0, n, 76);
        std::vector<std::vector<double>> refc;
        for (const Cfg& cf : kCfgs) {
            const std::vector<float> o = run(F.get(cf), d, n, p0, q, idx, true);
            const Err e = vs_ref(d, n, p0, q, idx, o, true, &refc);
            worst[std::string("peaked ") + cf.name].merge(e);
        }
        std::vector<float> kd(256);
        for (int j = 0; j < 2048; j += 64) {   // sample of the logits of query 0, head 0
            ref::kv_plane_decode(d, F.kp2.p + size_t(idx[size_t(j)]) * F.rb, kd.data());
            double a = 0;
            for (int i = 0; i < 256; ++i) a += double(q[size_t(i)]) * kd[size_t(i)];
            peak_logit = std::max(peak_logit, std::fabs(a) / 16.0);
        }
    }
    for (const auto& [k, e] : worst) {
        CHECK(e.max_rel < kTolOp);
        std::printf("    %-34s max rel %.2e  rel-L2 %.2e\n", k.c_str(), e.max_rel, e.l2);
    }
    const Err off = worst.at("off"), def = worst.at("default"), ns16 = worst.at(kCfgs[2].name);
    const Err poff = worst.at("peaked off"), pns = worst.at(std::string("peaked ") + kCfgs[2].name);
    // the split is as accurate as the single-threadgroup kernel (both ~fp32 rounding level)
    CHECK(def.l2 <= 4 * off.l2 + 1e-7 && ns16.l2 <= 4 * off.l2 + 1e-7 && pns.l2 <= 4 * poff.l2 + 1e-7);
    std::printf("    %d op calls; tol %.0e (max rel, floor 1e-2 max|ref|); peaked case: sampled |logit| up to %.1f\n", calls, kTolOp,
                peak_logit);
    CHECK(peak_logit > 20);
}

// =====================================================================================
// 2. single-split identity (queries with <= split_min keys are the pre-round kernel's bits)
// =====================================================================================
static void test_identity() {
    Fixture& F = *g_fx;
    int same_small = 0, small = 0, differ_big = 0, big = 0;
    Err e_big;
    for (const auto& [topk, M, p0, n] : std::vector<std::tuple<int, int, int64_t, int>>{
             {2048, 1024, 990, 64},     // the default: rows 990..1053 straddle 1024 keys -> merge path
             {2048, 1024, 1000, 1},     // decode below the threshold -> the one-dispatch path
             {2048, 1024, 1030, 1},     // decode above it
             {2048, 2047, 2000, 64},    // split only at the full selection (2048 keys)
             {1000, 300, 280, 64},      // another top-k / threshold
             {17, 5, 0, 30}}) {         // tiny: a 16-key split is the whole selection
        ref::DsaDims d = F.d;
        d.topk = topk;
        const std::vector<float> q = rand_q(n, uint64_t(p0 + 5), 0.5f);
        const std::vector<int32_t> idx = rand_idx(topk, p0, n, uint64_t(p0 + 6));
        const std::vector<float> o0 = run(F.get(kOff), d, n, p0, q, idx);
        const Cfg c{"t", 16, M};
        const std::vector<float> o1 = run(F.get(c), d, n, p0, q, idx);
        // A query splits iff its key count exceeds split_min AND the split width (16 here, and
        // nsplit >= 2 for every top-k below): otherwise split 0 holds all of its keys.
        for (int r = 0; r < n; ++r) {
            const int64_t keys = std::min<int64_t>(topk, p0 + r + 1);
            const bool eq = rows_equal(o0, size_t(r), o1, size_t(r), F.qd);
            if (keys <= M || keys <= c.keys) { ++small; same_small += eq; }
            else {
                ++big;
                differ_big += !eq;
                e_big.merge(cmp(&o1[size_t(r) * F.qd], &o0[size_t(r) * F.qd], F.qd));
            }
        }
    }
    CHECK(small > 0 && same_small == small);
    CHECK(big > 0 && differ_big == big && e_big.max_rel < kTolOp);
    std::printf("    rows that do not split (<= split_min keys, or <= one split's width): %d/%d bitwise the split-off kernel (incl."
                " rows inside chunks that take the merge path); split rows: %d/%d differ from it (split in effect), max rel %.1e\n",
                same_small, small, differ_big, big, e_big.max_rel);
}

// =====================================================================================
// 3. chunk invariance (bitwise) + negative control
// =====================================================================================
// Positions [P, P+total) as calls of the given sizes.
static std::vector<float> chunked(Backend& be, const ref::DsaDims& d, int64_t P, const std::vector<int>& sizes,
                                  const std::vector<float>& q, const std::vector<int32_t>& idx) {
    const size_t qd = g_fx->qd, K = size_t(d.topk);
    std::vector<float> out;
    int64_t at = 0;
    for (int m : sizes) {
        const std::vector<float> qs(q.begin() + std::ptrdiff_t(size_t(at) * qd), q.begin() + std::ptrdiff_t(size_t(at + m) * qd));
        const std::vector<int32_t> is(idx.begin() + std::ptrdiff_t(size_t(at) * K), idx.begin() + std::ptrdiff_t(size_t(at + m) * K));
        const std::vector<float> o = run(be, d, m, P + at, qs, is);
        out.insert(out.end(), o.begin(), o.end());
        at += m;
    }
    return out;
}
static std::vector<int> split_sizes(int total, int c) {
    std::vector<int> s;
    for (int a = 0; a < total; a += c) s.push_back(std::min(c, total - a));
    return s;
}

static void test_chunk_invariance() {
    Fixture& F = *g_fx;
    const ref::DsaDims d = F.d;
    int cases = 0, same = 0;
    for (const Cfg& cf : {kCfgs[1], kCfgs[2], kCfgs[3], Cfg{"(64, 0)", 64, 0}})
        for (int64_t P : {int64_t(1000), int64_t(2016), int64_t(4000)}) {
            const int total = 64;
            const std::vector<float> q = rand_q(total, uint64_t(P), 0.5f);
            const std::vector<int32_t> idx = rand_idx(d.topk, P, total, uint64_t(P + 1));
            Backend& be = F.get(cf);
            const std::vector<float> one = chunked(be, d, P, {64}, q, idx);
            for (const std::vector<int>& sz : {split_sizes(64, 1), std::vector<int>{48, 16}, split_sizes(64, 7), std::vector<int>{2, 62}}) {
                if (g_quick && sz.size() == 64 && P != 4000) continue;
                const std::vector<float> o = chunked(be, d, P, sz, q, idx);
                ++cases;
                same += o == one ? 1 : 0;
                if (!(o == one)) std::printf("    MISMATCH cfg %s P %lld sizes[0]=%d\n", cf.name, (long long)P, sz[0]);
            }
        }
    // several partial-buffer passes (200 queries > 127 per pass at nsplit 16; 31 at nsplit 64)
    for (const Cfg& cf : {kCfgs[2], kCfgs[3]}) {
        const int64_t P = 5000;
        const int total = 200;
        const std::vector<float> q = rand_q(total, 4242, 0.5f);
        const std::vector<int32_t> idx = rand_idx(d.topk, P, total, 4243);
        Backend& be = F.get(cf);
        const std::vector<float> one = chunked(be, d, P, {200}, q, idx);
        const std::vector<float> o = chunked(be, d, P, split_sizes(200, g_quick ? 50 : 1), q, idx);
        ++cases;
        same += o == one ? 1 : 0;
        // deferred: three calls in one command buffer share the partial buffer
        Pages ob(size_t(72) * F.qd * 4);
        be.register_region(ob.p, ob.n);
        float* oa = ob.as<float>();
        be.set_deferred(true);
        be.dsa_sparse_mqa(d, 64, P, q.data(), F.kp.p, F.vp.p, F.rb, idx.data(), oa);
        be.dsa_sparse_mqa(d, 1, P + 64, q.data() + 64 * F.qd, F.kp.p, F.vp.p, F.rb, idx.data() + 64 * 2048, oa + 64 * F.qd);
        be.dsa_sparse_mqa(d, 7, P + 65, q.data() + 65 * F.qd, F.kp.p, F.vp.p, F.rb, idx.data() + 65 * 2048, oa + 65 * F.qd);
        be.wait(be.submit());
        be.set_deferred(false);
        const bool def_same = std::memcmp(oa, one.data(), size_t(72) * F.qd * 4) == 0;
        be.unregister_region(ob.p, ob.n);
        ++cases;
        same += def_same;
    }
    CHECK(cases > 0 && same == cases);
    // negative control: an n-dependent layout (chunks at nsplit 16, decode at nsplit 32) -- both
    // within tolerance of the fp64 reference, so only the bitwise check can catch it
    int64_t P = 4000;
    const std::vector<float> q = rand_q(64, uint64_t(P), 0.5f);
    const std::vector<int32_t> idx = rand_idx(d.topk, P, 64, uint64_t(P + 1));
    const std::vector<float> chunk16 = chunked(F.get(kCfgs[2]), d, P, {64}, q, idx);
    const std::vector<float> dec32 = chunked(F.get(Cfg{"(64, 0)", 64, 0}), d, P, split_sizes(64, 1), q, idx);
    int rows_differ = 0;
    for (size_t r = 0; r < 64; ++r) rows_differ += !rows_equal(chunk16, r, dec32, r, F.qd);
    const Err e16 = vs_ref(d, 64, P, q, idx, chunk16, false, nullptr), e32 = vs_ref(d, 64, P, q, idx, dec32, false, nullptr);
    CHECK(rows_differ == 64 && e16.max_rel < kTolOp && e32.max_rel < kTolOp);
    std::printf("    %d chunkings (1 x 64 vs 64 x 1, 48+16, 7-chunks, 2+62; 200 queries in passes; deferred) at positions "
                "1000 / 2016 / 4000 / 5000, 4 split configs: %d/%d bitwise identical\n", cases, same, cases);
    std::printf("    negative control (n-dependent nsplit: chunk at 16, decode at 32): %d/64 rows differ bitwise -> caught;"
                " both within tolerance of fp64 (max rel %.1e / %.1e)\n", rows_differ, e16.max_rel, e32.max_rel);
}

// =====================================================================================
// 4. dispatch count: short context keeps the one-dispatch path
// =====================================================================================
static void test_dispatches() {
    Fixture& F = *g_fx;
    const ref::DsaDims d = F.d;
    Backend& be = F.get(kCfgs[1]);   // the default
    auto count = [&](int n, int64_t p0) {
        const std::vector<float> q = rand_q(n, 3, 0.5f);
        const std::vector<int32_t> idx = rand_idx(d.topk, p0, n, 4);
        const uint64_t d0 = be.batch_stats().dispatches;
        run(be, d, n, p0, q, idx);
        return be.batch_stats().dispatches - d0;
    };
    const BackendOptions def{};
    const uint64_t short1 = count(1, 575), short64 = count(64, 512), at_min = count(1, def.mqa_split_min - 1),
                   long1 = count(1, 8000), long200 = count(200, 4000);
    CHECK(short1 == 1 && short64 == 1 && at_min == 1 && long1 == 2 && long200 == 4);
    std::printf("    default (%d, %d): dispatches per op: decode at 576 keys %llu, 64-chunk ending at 576 %llu, decode at %d keys %llu"
                " (pre-round path); decode at 2048 keys %llu (MQA + merge), 200-query chunk %llu (2 passes)\n",
                def.mqa_split_keys, def.mqa_split_min, (unsigned long long)short1, (unsigned long long)short64, def.mqa_split_min,
                (unsigned long long)at_min, (unsigned long long)long1, (unsigned long long)long200);
}

// =====================================================================================
// 5. mini-model, split forced
// =====================================================================================
static std::string write_model(const char* name, synth::MiniDims dd, uint64_t seed) {
    const std::string dir = g_dir + "/" + name;
    mkdir(dir.c_str(), 0755);
    synth::write_synth_model(dir, dd, seed);
    return dir;
}
static int argmax(const float* x, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i) if (x[i] > x[b]) b = i;
    return b;
}

// In-forward witness: every op on a split-forced Metal backend (synchronous: set_deferred is
// not forwarded, glue ops fall back to the Backend defaults); each dsa_sparse_mqa call is also
// run on a split-off Metal backend on the same inputs and compared.
class MqaWitness final : public Backend {
public:
    std::unique_ptr<Backend> sp, off;
    int calls = 0, split_calls = 0;
    size_t rows = 0, rows_differ = 0;
    Err e;
    MqaWitness(int keys, int min) : sp(make_backend(BackendKind::Metal, split_opts(keys, min))),
                                    off(make_backend(BackendKind::Metal, split_opts(0, 0))) {}
    BackendKind kind() const override { return BackendKind::Metal; }
    void register_region(const void* b, size_t l) override { sp->register_region(b, l); off->register_region(b, l); }
    void unregister_region(const void* b, size_t l) override { sp->unregister_region(b, l); off->unregister_region(b, l); }
    void check_dims(const ref::GdpDims& g, const ref::DsaDims& d) const override { sp->check_dims(g, d); }
    int expert_batch() const override { return sp->expert_batch(); }
    void matmul(const ref::DenseW& W, const float* X, int n, float* Y) override { sp->matmul(W, X, n, Y); }
    void gdp_mixer(const ref::GdpDims& d, const ref::GdpParams& p, int n, const GdpProj& in, ref::GdpState s, float* y) override {
        sp->gdp_mixer(d, p, n, in, s, y);
    }
    void dsa_kv_append(const ref::DsaDims& d, int n, const float* k, const float* v, uint8_t* kr, uint8_t* vr, size_t rb,
                       float f) override {
        sp->dsa_kv_append(d, n, k, v, kr, vr, rb, f);
    }
    void dsa_indexer_k_append(const ref::DsaDims& d, int n, const float* kr, const float* w, const float* b, float ep,
                              uint8_t* k, float* sc) override {
        sp->dsa_indexer_k_append(d, n, kr, w, b, ep, k, sc);
    }
    void dsa_indexer_topk(const ref::DsaDims& d, int n, int64_t p0, const float* q, const float* w, const uint8_t* k,
                          const float* sc, int32_t* idx) override {
        sp->dsa_indexer_topk(d, n, p0, q, w, k, sc, idx);
    }
    void dsa_sparse_mqa(const ref::DsaDims& d, int n, int64_t p0, const float* q, const uint8_t* k, const uint8_t* v,
                        size_t rb, const int32_t* idx, float* out) override {
        const size_t qd = size_t(d.HQ) * size_t(d.HD);
        std::vector<float> o0(size_t(n) * qd);
        off->dsa_sparse_mqa(d, n, p0, q, k, v, rb, idx, o0.data());
        const uint64_t d0 = sp->batch_stats().dispatches;
        sp->dsa_sparse_mqa(d, n, p0, q, k, v, rb, idx, out);
        ++calls;
        split_calls += sp->batch_stats().dispatches - d0 > 1;
        for (int r = 0; r < n; ++r) {
            ++rows;
            rows_differ += std::memcmp(out + size_t(r) * qd, &o0[size_t(r) * qd], qd * 4) != 0;
        }
        e.merge(cmp(out, o0.data(), o0.size()));
    }
    void experts(const ExpertShape& s, const ExpertCall* c, int nc) override { sp->experts(s, c, nc); }
};

static void test_model() {
    synth::MiniDims md;   // test_longctx.cpp test_model_metal: real per-head dims, top-k 64
    md.D = 64; md.V = 2048; md.hidden_dim = 96; md.S = 3;
    md.gH = 2; md.gDK = 128; md.gDV = 16; md.gNH = 3; md.gK = 4;
    md.HQ = 16; md.HD = 256; md.HI = 4; md.DI = 128; md.topk = 64;
    md.E = 16; md.topk_e = 4; md.latent = 32; md.ehidden = 64;
    md.out_gain = 0.01f; md.max_forget = 0.f;
    const std::string dir = write_model("mqa_model", md, 4321);
    WeightStore ws(dir);
    const ModelParams p = ModelParams::load(dir + "/params.json");
    const int V = p.vocab_size, T = g_quick ? 160 : 400, STEPS = 6;
    std::vector<int32_t> prompt;
    {
        Rng r(777);
        for (int i = 0; i < T; ++i) prompt.push_back(int32_t(1000 + r.next() % uint64_t(V - 1000)));
    }
    auto cfg_of = [&](BackendKind k, int chunk, int keys, int min) {
        EngineConfig c;
        c.n_slots = 1;
        c.capacity = T + STEPS + 8;
        c.prefill_chunk = chunk;
        c.arena_budget = 48ull * 16384;
        c.backend = k;
        c.backend_opts.mqa_split_keys = keys;
        c.backend_opts.mqa_split_min = min;
        c.backend_opts.mma_dense_min = 0;   // every chunk size on the per-token-bitwise dense kernels (isolates MQA)
        return c;
    };
    using Logits = std::vector<std::vector<float>>;
    auto run_model = [&](const EngineConfig& c, const std::vector<int32_t>& forced, bool verify3) {
        NemoModel m(ws, dir, p, c);
        Logits lg;
        lg.push_back(m.prefill(prompt, 0));
        if (verify3) {   // the first 3 forced tokens in ONE forward (a speculative verify's shape)
            std::vector<float> all;
            m.forward(forced.data(), 3, 0, &all, nullptr);
            for (int i = 0; i < 3; ++i) lg.emplace_back(all.begin() + std::ptrdiff_t(size_t(i) * size_t(V)), all.begin() + std::ptrdiff_t(size_t(i + 1) * size_t(V)));
            for (int i = 3; i < STEPS; ++i) lg.push_back(m.decode_step(0, forced[size_t(i)]));
        } else {
            for (int i = 0; i < STEPS; ++i) lg.push_back(m.decode_step(0, forced[size_t(i)]));
        }
        return lg;
    };
    // CPU transcript (greedy) -> forced tokens for every run
    std::vector<int32_t> forced;
    Logits cpu;
    {
        NemoModel m(ws, dir, p, cfg_of(BackendKind::Cpu, 64, 0, 0));
        cpu.push_back(m.prefill(prompt, 0));
        for (int i = 0; i < STEPS; ++i) {
            forced.push_back(argmax(cpu.back().data(), V));
            cpu.push_back(m.decode_step(0, forced.back()));
        }
    }
    const Clock::time_point t0 = Clock::now();
    const Logits off = run_model(cfg_of(BackendKind::Metal, 64, 0, 0), forced, false);
    const Logits s64 = run_model(cfg_of(BackendKind::Metal, 64, 16, 0), forced, false);
    const Logits s40 = run_model(cfg_of(BackendKind::Metal, 40, 16, 0), forced, false);
    const Logits s1 = run_model(cfg_of(BackendKind::Metal, 1, 16, 0), forced, false);
    const Logits sv = run_model(cfg_of(BackendKind::Metal, 64, 16, 0), forced, true);
    const Logits id = run_model(cfg_of(BackendKind::Metal, 64, 16, 64), forced, false);   // split_min >= top-k
    const double ms = ms_since(t0);
    const bool chunk_same = s40 == s64 && s1 == s64, verify_same = sv == s64, ident = id == off;
    Err e_split_off, e_split_cpu, e_off_cpu;
    int agree = 0;
    for (size_t i = 0; i < cpu.size(); ++i) {
        e_split_off.merge(cmp(s64[i].data(), off[i].data(), size_t(V)));
        e_split_cpu.merge(cmp(s64[i].data(), cpu[i].data(), size_t(V)));
        e_off_cpu.merge(cmp(off[i].data(), cpu[i].data(), size_t(V)));
        agree += argmax(s64[i].data(), V) == argmax(cpu[i].data(), V);
    }
    const bool differs = !(s64 == off);
    // the split in effect inside the forward: op-level witness (the logits alone may not show it:
    // out_gain 0.01 scales every block's output, so ulp-level attention differences can vanish)
    MqaWitness* w = nullptr;   // owned by mw (alive until the end of this function)
    EngineConfig cw = cfg_of(BackendKind::Metal, 64, 16, 0);
    cw.backend_factory = [&w] {
        auto b = std::make_unique<MqaWitness>(16, 0);
        w = b.get();
        return std::unique_ptr<Backend>(std::move(b));
    };
    NemoModel mw(ws, dir, p, cw);
    mw.prefill(prompt, 0);
    for (int i = 0; i < STEPS; ++i) mw.decode_step(0, forced[size_t(i)]);
    CHECK(chunk_same && verify_same && ident);
    CHECK(w && w->calls > 0 && w->split_calls == w->calls && w->rows_differ > 0 && w->e.max_rel < kTolOp);
    CHECK(e_split_off.l2 < 1e-4 && agree == int(cpu.size()) && e_split_cpu.l2 <= std::max(2.0 * e_off_cpu.l2, 1e-5));
    std::printf("    [metal mini, real head dims, top-k %d, prompt %d + %d decode steps, 16-key splits -> nsplit 4]\n", p.dsa.topk, T, STEPS);
    std::printf("      split: chunk 64 == chunk 40 == chunk 1 %s; 3-token forward == 3 decode steps %s (bitwise, every logit)\n",
                chunk_same ? "yes" : "NO", verify_same ? "yes" : "NO");
    std::printf("      split vs split off logits: rel-L2 %.2e (bitwise differ: %s); vs cpu rel-L2 %.2e (split off vs cpu %.2e), argmax %d/%zu;"
                " split_min >= top-k == split off bitwise: %s (%.0f ms)\n",
                e_split_off.l2, differs ? "yes" : "no", e_split_cpu.l2, e_off_cpu.l2, agree, cpu.size(), ident ? "yes" : "NO", ms);
    if (w)
        std::printf("      in-forward witness: %d dsa_sparse_mqa calls (%d took the split + merge path), %zu/%zu query rows differ"
                    " bitwise from split off, max rel %.1e (tol %.0e)\n",
                    w->calls, w->split_calls, w->rows_differ, w->rows, w->e.max_rel, kTolOp);
}

// =====================================================================================
int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_mqa <scratch dir> [--quick]\n");
        return 2;
    }
    g_dir = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--quick") g_quick = true;
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    unsetenv("NEMO_MQA_SPLIT_KEYS");   // every backend here gets explicit split options
    unsetenv("NEMO_MQA_SPLIT_MIN");
    mkdir(g_dir.c_str(), 0755);
    g_cpu = make_cpu_backend();
    try {
        g_fx = new Fixture();
        g_fx->get(kOff);
    } catch (const std::exception& ex) {
        std::printf("metal backend unavailable (%s)\n", ex.what());
        return 1;
    }
    struct T { const char* name; void (*fn)(); };
    const T tests[] = {
        {"split-K op vs fp64 reference (top-k, n, key counts, configs, holes, peaked)", test_op_vs_ref},
        {"single-split identity: <= split_min keys == the split-off kernel (bitwise)", test_identity},
        {"chunk invariance (bitwise) + n-dependent-split negative control", test_chunk_invariance},
        {"dispatch count: short context keeps the one-dispatch path", test_dispatches},
        {"mini-model (real head dims), split forced: chunking, verify, tolerance", test_model},
    };
    int passed = 0, n = 0;
    const Clock::time_point t_all = Clock::now();
    for (const T& t : tests) {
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
        std::printf("[%s] %-76s %8.0f ms\n", ok ? "PASS" : "FAIL", t.name, ms_since(t0));
        std::fflush(stdout);
    }
    delete g_fx;
    g_fx = nullptr;
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
    std::printf("%d/%d tests passed, %d checks, %d failed (%.1f s, max RSS %.0f MB)%s\n", passed, n, g_checks, g_failed,
                ms_since(t_all) / 1e3, double(u.ru_maxrss) / 1048576.0, g_quick ? " [quick]" : "");
    return g_failed ? 1 : 0;
}
