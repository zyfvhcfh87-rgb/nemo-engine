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

int sampler_probs(const float* logits, int V, const SamplerParams& p, float* probs,
                  std::vector<double>* scratch) {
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
        return 1;
    }

    std::vector<double> local;
    std::vector<double>& e = scratch ? *scratch : local;
    e.resize(size_t(V));
    const double invT = 1.0 / double(p.temperature);
    const double thr = p.min_p > 0.f ? double(p.min_p) : 0.0;  // e_max == 1
    double kept = 0.0;
    int n_kept = 0;
    for (int i = 0; i < V; ++i) {
        double x = std::exp((double(logits[i]) - double(mx)) * invT);  // -inf -> 0
        if (x <= 0.0 || x < thr) x = 0.0;
        e[size_t(i)] = x;
        if (x > 0.0) { kept += x; ++n_kept; }
    }

    if (p.top_p < 1.f && n_kept > 1) {
        std::vector<int> idx;
        idx.reserve(size_t(n_kept));
        for (int i = 0; i < V; ++i)
            if (e[size_t(i)] > 0.0) idx.push_back(i);
        std::sort(idx.begin(), idx.end(), [&](int a, int b) {
            return e[size_t(a)] != e[size_t(b)] ? e[size_t(a)] > e[size_t(b)] : a < b;
        });
        const double target = double(p.top_p) * kept;
        double cum = 0.0;
        size_t cut = idx.size();
        for (size_t j = 0; j < idx.size(); ++j) {
            cum += e[size_t(idx[j])];
            if (cum >= target) { cut = j + 1; break; }
        }
        kept = 0.0;
        for (size_t j = 0; j < cut; ++j) kept += e[size_t(idx[j])];
        for (size_t j = cut; j < idx.size(); ++j) e[size_t(idx[j])] = 0.0;
        n_kept = int(cut);
    }

    const double inv = 1.0 / kept;
    for (int i = 0; i < V; ++i) probs[i] = float(e[size_t(i)] * inv);
    return n_kept;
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
    sampler_probs(logits, V, params_, probs_.data(), &scratch_);
    return probs_;
}

int32_t Sampler::sample(const float* logits, int V) {
    probs(logits, V);
    return sample_from_probs(probs_.data(), V, rng_.uniform());
}

}  // namespace nemo
