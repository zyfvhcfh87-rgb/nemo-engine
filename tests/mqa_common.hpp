// Shared synthetic fixture for the split-K sparse MQA round (tests/test_mqa.cpp,
// tests/mqa_bench.cpp). SYNTHETIC tensors only: K/V plane rows are encoded from Gaussian
// vectors with the engine's own codec (ref::kv_plane_encode via the CPU backend); nothing here
// opens weights/**, a real tekken.json / params.json / manifest.json or ~/Downloads/**.
#pragma once
#include <sys/mman.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

#include "core/backend.hpp"
#include "core/cpu_ops.hpp"
#include "core/sampler.hpp"

namespace mqa {

using namespace nemo;

struct Gauss {
    Rng r;
    explicit Gauss(uint64_t s) : r(s) {}
    float operator()() {
        double u1 = r.uniform(), u2 = r.uniform();
        if (u1 < 1e-300) u1 = 1e-300;
        return float(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

// Page-aligned anonymous mapping the Metal backend binds in place (like the engine's caches
// and workspace). The destructor keeps the range reserved (PROT_NONE) so a backend that still
// has it registered can never resolve a later allocation to stale pages (see test_longctx.cpp).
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

// rows K/V plane rows (fp8 + pow2 group scales), encoded in 4,096-row blocks. kscale > 1
// spreads the attention logits (large |q.k| -> peaked softmax, large lse values).
inline void fill_planes(Backend& cpu, const ref::DsaDims& d, int64_t rows, uint8_t* kp, uint8_t* vp, uint64_t seed,
                        float kscale = 1.f) {
    const size_t rb = size_t(d.kv_plane_row_bytes()), HD = size_t(d.HD);
    Gauss g(seed);
    std::vector<float> k, v;
    for (int64_t b0 = 0; b0 < rows; b0 += 4096) {
        const int64_t m = std::min<int64_t>(4096, rows - b0);
        k.resize(size_t(m) * HD);
        v.resize(k.size());
        for (float& x : k) x = kscale * g();
        for (float& x : v) x = g();
        cpu.dsa_kv_append(d, int(m), k.data(), v.data(), kp + size_t(b0) * rb, vp + size_t(b0) * rb, rb, 0.f);
    }
}

// One selection row for the query at absolute position t (the dsa_indexer_topk contract:
// ascending, unique, within [0, t], min(t+1, K) entries, then -1 padding). Past the top-k the
// K keys are spread over the whole context (one per stride, jittered), as a long-context
// selection is.
inline void select_row(int64_t t, int K, Rng& r, int32_t* row) {
    const int64_t n = t + 1;
    if (n <= K) {
        for (int64_t j = 0; j < K; ++j) row[j] = j < n ? int32_t(j) : -1;
        return;
    }
    for (int j = 0; j < K; ++j) {
        const int64_t lo = int64_t(j) * n / K, hi = int64_t(j + 1) * n / K;   // [lo, hi), non-empty
        row[j] = int32_t(lo + int64_t(r.next() % uint64_t(hi - lo)));
    }
}

// Independent sparse attention (fp64) for one query at position t over its selection: rows
// decoded with the engine's KV codec, softmax(q . k / sqrt(HD)), out = sum p v. Entries < 0 or
// > t are skipped (the kernel's slot rule).
inline void ref_mqa(const ref::DsaDims& d, const float* q, const uint8_t* kr, const uint8_t* vr, size_t rb, const int32_t* idx,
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

// Max elementwise relative error with a floor of 1e-2 * max|ref| (test_longctx.cpp /
// test_metal_equiv.cpp kTolOp convention) and rel-L2.
struct Err {
    double max_rel = 0, l2 = 0;
    void merge(const Err& o) {
        max_rel = std::max(max_rel, o.max_rel);
        l2 = std::max(l2, o.l2);
    }
};
template <class R>
inline Err cmp(const float* a, const R* ref, size_t n) {
    Err e;
    double ref_max = 0;
    for (size_t i = 0; i < n; ++i) ref_max = std::max(ref_max, std::fabs(double(ref[i])));
    const double floor = ref_max > 0 ? 1e-2 * ref_max : 1e-30;
    double dd = 0, rr = 0;
    for (size_t i = 0; i < n; ++i) {
        const double x = double(a[i]) - double(ref[i]);
        if (!std::isfinite(x)) { e.max_rel = e.l2 = INFINITY; return e; }
        dd += x * x;
        rr += double(ref[i]) * double(ref[i]);
        e.max_rel = std::max(e.max_rel, std::fabs(x) / std::max(std::fabs(double(ref[i])), floor));
    }
    e.l2 = rr > 0 ? std::sqrt(dd / rr) : std::sqrt(dd);
    return e;
}

inline BackendOptions split_opts(int keys, int min) {
    BackendOptions o;
    o.mqa_split_keys = keys;
    o.mqa_split_min = min;
    return o;
}

}  // namespace mqa
