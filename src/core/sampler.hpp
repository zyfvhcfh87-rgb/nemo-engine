// Seeded token sampling from logits: temperature, min_p, top_p.
//
// Model-card defaults: temperature 1.0, top_p 1.0, min_p 0.005.
//
// Pipeline (vLLM v1 order: min_p is a logits processor that runs before the
// top-k/top-p sampler). All arithmetic is in double; the output is float.
//   1. validate: NaN or +inf logits throw std::invalid_argument. -inf means
//      "banned" (probability 0). At least one logit must be finite.
//   2. temperature: T == 0 is greedy. probs = one-hot at argmax, and ties go to
//      the lowest token id. T > 0: e_i = exp((l_i - max l) / T), so e_max = 1.
//   3. min_p: keep i iff e_i >= min_p * e_max (inclusive). min_p <= 0 disables.
//   4. top_p (only if top_p < 1): sort the kept tokens by probability
//      descending, ties by token id ascending. Keep the shortest prefix whose
//      mass reaches top_p * kept_mass. The first token is always kept.
//   5. renormalise. probs[i] = 0 for every filtered token. A kept token whose
//      probability is below the smallest float denormal (~1.4e-45, e.g.
//      T = 0.01 with a logit gap > 1) also rounds to 0, so it is never sampled.
//      The lost mass is < V * 1.4e-45.
// The dense processed distribution (sampler_probs) is also the p / q that the
// MTP verifier consumes (mtp.hpp). Target and draft must use the same params.
//
// Draw: sample_from_probs(probs, u) walks token ids 0..V-1 in order and returns
// the first i whose cumulative mass exceeds u * total. Zero-probability tokens
// can never be returned. Determinism: Rng is xoshiro256** seeded by splitmix64
// (no std:: distributions, so results are identical across standard libraries),
// and each Sampler::sample() consumes exactly one Rng::uniform().
//
// Cost at V = 262,144 (lm-head round): the implementation skips exp() for logits provably
// below the min_p cut, partially sorts for top_p and draws over the candidate ids only --
// every output bit is that of the plain definition above (tests/test_kvsam.cpp compares
// against a verbatim copy of it). Defaults 0.94 -> ~0.3 ms; T 0.7 / top_p 0.95 16.5 -> ~1.3 ms.
#pragma once
#include <cstdint>
#include <vector>

namespace nemo {

struct SamplerParams {
    float temperature = 1.0f;
    float top_p = 1.0f;
    float min_p = 0.005f;
};

class Rng {
public:
    explicit Rng(uint64_t seed = 0) { reseed(seed); }
    void reseed(uint64_t seed);
    uint64_t next();                // xoshiro256**
    double uniform();               // [0, 1), 53-bit resolution
    const uint64_t* state() const { return s_; }

private:
    uint64_t s_[4];
};

// Processed distribution of `logits` under `p`, written to probs[0..V) (sums to 1
// up to float rounding). Returns the number of tokens with nonzero probability.
// `scratch` is optional reusable storage, to avoid per-call allocation at
// V = 262,144.
int sampler_probs(const float* logits, int V, const SamplerParams& p, float* probs,
                  std::vector<double>* scratch = nullptr);
// sampler_probs plus: ids_out = ascending ids of the candidate (nonzero/superset) tokens,
// top_out = largest processed probability. Lets a drafter draw and read q_top without
// rescanning V (same probs bits as sampler_probs).
int sampler_probs_ids(const float* logits, int V, const SamplerParams& p, float* probs,
                      std::vector<double>* scratch, std::vector<int>* ids_out, float* top_out = nullptr);

// Inverse-CDF draw in token-id order, u in [0, 1). Throws std::invalid_argument
// when every probability is zero.
int32_t sample_from_probs(const float* probs, int V, double u);
// Same draw restricted to the candidate ids from sampler_probs_ids (identical token: the
// skipped entries are zeros and add nothing to either running sum).
int32_t sample_from_probs_ids(const float* probs, const std::vector<int>& ids, double u);

class Sampler {
public:
    Sampler(SamplerParams p, uint64_t seed) : params_(p), rng_(seed) {}
    // Runs sampler_probs, then sample_from_probs(probs, rng.uniform()).
    int32_t sample(const float* logits, int V);
    // Processed distribution only; consumes no randomness.
    const std::vector<float>& probs(const float* logits, int V);
    const std::vector<float>& last_probs() const { return probs_; }

    const SamplerParams& params() const { return params_; }
    Rng& rng() { return rng_; }

private:
    SamplerParams params_;
    Rng rng_;
    std::vector<float> probs_;
    std::vector<double> scratch_;
    std::vector<int> ids_;           // ascending candidate ids of the last probs() (fast draw)
};

}  // namespace nemo
