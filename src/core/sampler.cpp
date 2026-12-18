#include "core/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace nemo {

// ---- Rng ----------------------------------------------------------------------------

namespace {
inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
}  // namespace

void Rng::reseed(uint64_t seed) {
    uint64_t x = seed;
    for (auto& w : s_) w = splitmix64(x);
}

uint64_t Rng::next() {
    const uint64_t r = rotl(s_[1] * 5, 7) * 9;
    const uint64_t t = s_[1] << 17;
    s_[2] ^= s_[0];
    s_[3] ^= s_[1];
    s_[1] ^= s_[2];
    s_[0] ^= s_[3];
    s_[2] ^= t;
    s_[3] = rotl(s_[3], 45);
    return r;
}

double Rng::uniform() { return double(next() >> 11) * 0x1.0p-53; }

// ---- distribution -------------------------------------------------------------------

namespace {
// sampler_probs + the ascending ids of every token that may be nonzero (a superset of the
// nonzero probs: top_p-cut and denormal-rounded ids stay listed with probs 0).
int probs_impl(const float* logits, int V, const SamplerParams& p, float* probs, std::vector<double>* scratch,
               std::vector<int>& kept_ids) {
    if (V <= 0 || !logits || !probs) throw std::invalid_argument("sampler_probs: empty input");
    if (!(p.temperature >= 0.f) || !(p.top_p > 0.f && p.top_p <= 1.f) || !(p.min_p <= 1.f))
        throw std::invalid_argument("sampler_probs: bad params");

    int arg = -1;
    float mx = -INFINITY;
    for (int i = 0; i < V; ++i) {
        float l = logits[i];
        if (std::isnan(l) || l == INFINITY) throw std::invalid_argument("sampler_probs: NaN/+inf logit");
        if (l > mx) { mx = l; arg = i; }  // strict: lowest id wins ties
    }
    if (arg < 0) throw std::invalid_argument("sampler_probs: all logits are -inf");

    if (p.temperature == 0.f) {
        std::fill(probs, probs + V, 0.f);
        probs[arg] = 1.f;
        kept_ids.assign(1, arg);
        return 1;
    }

    // Fast path (lm-head round, REPORT-lmhead.md §4), bit-identical to the plain
    // definition above (tests/test_kvsam.cpp keeps a verbatim copy of the old loop and
    // compares every float):
    //  - min_p: e_i = exp(z_i) with z_i = (l_i - max) / T, and e_i < min_p iff z_i < log(min_p).
    //    A logit whose z is below log(min_p) by more than 1e-9 (>> the 1-ulp error of
    //    exp / log) is dropped without calling exp(); everything else takes the exact old
    //    test. At V = 262144 and min_p 0.005 that skips all but a few hundred exp() calls.
    //  - only kept ids are visited after that (ascending id: the same summation order as
    //    the full loop, whose zero terms add nothing).
    //  - top_p: the sorted prefix up to the cut is found by partial_sort on a growing
    //    prefix; the order (probability desc, id asc) is total, so the prefix and therefore
    //    every cumulative sum are the ones the full sort gives.
    std::vector<double> local;
    std::vector<double>& e = scratch ? *scratch : local;
    e.resize(size_t(V));
    const double invT = 1.0 / double(p.temperature);
    const double thr = p.min_p > 0.f ? double(p.min_p) : 0.0;  // e_max == 1
    const double zcut = thr > 0.0 ? std::log(thr) - 1e-9 : -INFINITY;
    kept_ids.clear();
    double kept = 0.0;
    for (int i = 0; i < V; ++i) {
        const double z = (double(logits[i]) - double(mx)) * invT;
        if (!(z >= zcut)) continue;                              // certainly below min_p (or -inf)
        const double x = std::exp(z);
        if (x <= 0.0 || x < thr) continue;
        e[size_t(i)] = x;
        kept += x;
        kept_ids.push_back(i);
    }
    int n_kept = int(kept_ids.size());

    if (p.top_p < 1.f && n_kept > 1) {
        std::vector<int> idx(kept_ids);
        auto cmp = [&](int a, int b) { return e[size_t(a)] != e[size_t(b)] ? e[size_t(a)] > e[size_t(b)] : a < b; };
        const double target = double(p.top_p) * kept;
        size_t cut = idx.size(), k = std::min<size_t>(idx.size(), 64);
        for (;;) {
            std::partial_sort(idx.begin(), idx.begin() + std::ptrdiff_t(k), idx.end(), cmp);
            double cum = 0.0;
            bool hit = false;
            for (size_t j = 0; j < k; ++j) {
                cum += e[size_t(idx[j])];
                if (cum >= target) { cut = j + 1; hit = true; break; }
            }
            if (hit || k == idx.size()) break;
            k = std::min(idx.size(), k * 8);
        }
        kept = 0.0;
        for (size_t j = 0; j < cut; ++j) kept += e[size_t(idx[j])];
        for (size_t j = cut; j < idx.size(); ++j) e[size_t(idx[j])] = 0.0;
        n_kept = int(cut);
    }

    const double inv = 1.0 / kept;
    std::fill(probs, probs + V, 0.f);
    for (int i : kept_ids) probs[i] = float(e[size_t(i)] * inv);
    return n_kept;
}

// sample_from_probs restricted to `ids` (ascending, a superset of the nonzero probs): the
// skipped entries are zeros, which add nothing to either running sum -> the same draw.
int32_t draw_ids(const float* probs, const std::vector<int>& ids, double u) {
    double total = 0.0;
    int last = -1;
    for (int i : ids)
        if (probs[i] > 0.f) { total += probs[i]; last = i; }
    if (last < 0) throw std::invalid_argument("sample_from_probs: zero distribution");
    const double target = u * total;
    double cum = 0.0;
    for (int i : ids) {
        cum += probs[i];
        if (cum > target && probs[i] > 0.f) return i;
    }
    return last;
}
}  // namespace

int sampler_probs(const float* logits, int V, const SamplerParams& p, float* probs, std::vector<double>* scratch) {
    thread_local std::vector<int> ids;
    return probs_impl(logits, V, p, probs, scratch, ids);
}

int sampler_probs_ids(const float* logits, int V, const SamplerParams& p, float* probs, std::vector<double>* scratch,
                      std::vector<int>* ids, float* top_out) {
    const int n = probs_impl(logits, V, p, probs, scratch, *ids);
    if (top_out) {
        float top = 0.f;
        if (V > 0) top = 1.f;   // temperature 0 path: one-hot; otherwise overwritten below
        if (p.temperature > 0.f) {
            top = 0.f;
            for (int i : *ids)
                if (probs[i] > top) top = probs[i];
        }
        *top_out = top;
    }
    return n;
}

int32_t sample_from_probs_ids(const float* probs, const std::vector<int>& ids, double u) {
    return draw_ids(probs, ids, u);
}

int32_t sample_from_probs(const float* probs, int V, double u) {
    double total = 0.0;
    int last = -1;
    for (int i = 0; i < V; ++i)
        if (probs[i] > 0.f) { total += probs[i]; last = i; }
    if (last < 0) throw std::invalid_argument("sample_from_probs: zero distribution");
    const double target = u * total;
    double cum = 0.0;
    for (int i = 0; i < V; ++i) {
        cum += probs[i];
        if (cum > target && probs[i] > 0.f) return i;
    }
    return last;  // u * total rounded up to total
}

// ---- Sampler --------------------------------------------------------------------------

const std::vector<float>& Sampler::probs(const float* logits, int V) {
    probs_.resize(size_t(V));
    probs_impl(logits, V, params_, probs_.data(), &scratch_, ids_);
    return probs_;
}

int32_t Sampler::sample(const float* logits, int V) {
    probs(logits, V);
    return draw_ids(probs_.data(), ids_, rng_.uniform());   // == sample_from_probs(probs_, V, u)
}

}  // namespace nemo
