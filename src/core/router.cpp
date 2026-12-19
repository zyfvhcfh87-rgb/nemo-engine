#include "core/router.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace nemo {
namespace router {

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu))  // NaN -> quiet NaN
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

float load_bf16(const uint8_t* p) {
    uint16_t h = static_cast<uint16_t>(p[0] | (p[1] << 8));
    return bf16_to_f32(h);
}

float load_f32(const uint8_t* p) {
    uint32_t u = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                 (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

float sigmoid(float x) {
    // Branch on sign so exp() never overflows: large |x| saturates to 0 / 1 cleanly.
    if (x >= 0.0f) return 1.0f / (1.0f + std::exp(-x));
    float e = std::exp(x);
    return e / (1.0f + e);
}

Selection select_experts_f32(const float* logits, const float* biases, size_t n, int k,
                             BiasSpace space) {
    Selection out;
    if (n == 0 || k <= 0) return out;
    size_t kk = std::min(static_cast<size_t>(k), n);

    std::vector<float> s(n), sel(n);
    for (size_t i = 0; i < n; ++i) {
        float b = biases ? biases[i] : 0.0f;
        s[i] = sigmoid(logits[i]);  // mixing weights use the unbiased s in both readings
        sel[i] = space == BiasSpace::Score ? s[i] + b : sigmoid(logits[i] + b);
    }

    // Deterministic total order: biased score desc, then expert id asc. NaN
    // scores (a NaN logit or bias) sort last, so a NaN never displaces a finite
    // expert and the comparator stays a strict weak ordering.
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    auto better = [&](int a, int b) {
        float x = sel[a], y = sel[b];
        bool xn = std::isnan(x), yn = std::isnan(y);
        if (xn != yn) return yn;
        if (!xn && x != y) return x > y;
        return a < b;
    };
    std::partial_sort(idx.begin(), idx.begin() + static_cast<long>(kk), idx.end(), better);

    double denom = 0.0;
    for (size_t j = 0; j < kk; ++j) denom += s[idx[j]];
    out.reserve(kk);
    for (size_t j = 0; j < kk; ++j) {
        float w = denom > 0.0 ? static_cast<float>(s[idx[j]] / denom) : 1.0f / static_cast<float>(kk);
        out.emplace_back(idx[j], w);
    }
    return out;
}

Selection select_experts(const uint8_t* gate_row_bf16, const uint8_t* biases_f32, size_t n, int k,
                         BiasSpace space) {
    std::vector<float> logits(n), bias;
    for (size_t i = 0; i < n; ++i) logits[i] = load_bf16(gate_row_bf16 + 2 * i);
    if (biases_f32) {
        bias.resize(n);
        for (size_t i = 0; i < n; ++i) bias[i] = load_f32(biases_f32 + 4 * i);
    }
    return select_experts_f32(logits.data(), biases_f32 ? bias.data() : nullptr, n, k, space);
}

void router_logits(const uint8_t* gate_w_bf16, const float* x, size_t n_experts, size_t dim,
                   float* out) {
    for (size_t e = 0; e < n_experts; ++e) {
        const uint8_t* row = gate_w_bf16 + 2 * e * dim;
        float acc = 0.0f;
        for (size_t d = 0; d < dim; ++d) acc += load_bf16(row + 2 * d) * x[d];
        out[e] = acc;
    }
}

RouteResult route(const uint8_t* gate_w_bf16, const float* x, size_t dim, const uint8_t* biases_f32,
                  const RouterParams& p) {
    size_t n = static_cast<size_t>(p.n_experts);
    std::vector<float> logits(n), bias;
    router_logits(gate_w_bf16, x, n, dim, logits.data());
    if (biases_f32) {
        bias.resize(n);
        for (size_t i = 0; i < n; ++i) bias[i] = load_f32(biases_f32 + 4 * i);
    }
    RouteResult r;
    r.experts = select_experts_f32(logits.data(), biases_f32 ? bias.data() : nullptr, n, p.top_k,
                                   p.bias_space);
    r.routed_scale = p.routed_scale;
    r.shared_weight = 1.0f;
    return r;
}

std::vector<int> vote_select(const std::vector<uint32_t>& votes, int min_votes, int top_b) {
    const uint32_t thr = static_cast<uint32_t>(std::max(1, min_votes));
    std::vector<int> ids;
    for (size_t e = 0; e < votes.size(); ++e)
        if (votes[e] >= thr) ids.push_back(static_cast<int>(e));
    if (top_b > 0 && ids.size() > static_cast<size_t>(top_b)) {
        // stable on ascending ids: equal votes keep the lower id first
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return votes[size_t(a)] > votes[size_t(b)]; });
        ids.resize(static_cast<size_t>(top_b));
        std::sort(ids.begin(), ids.end());
    }
    return ids;
}

std::vector<int> vote_select_ranked(const std::vector<uint32_t>& votes, int min_votes, int top_b) {
    std::vector<int> ids = vote_select(votes, min_votes, top_b);   // ascending ids
    // stable on ascending ids: equal votes keep the lower id first
    std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return votes[size_t(a)] > votes[size_t(b)]; });
    return ids;
}

}  // namespace router
}  // namespace nemo
