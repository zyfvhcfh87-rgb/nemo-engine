// MoE router: top-k expert selection for Mistral 5 Nano (NemoChonk-Nano-95B-A7B).
//
// Pure C++17, std-only, no weights needed: everything takes raw pointers +
// lengths, so a row can come straight from a WeightStore mmap (64 B aligned) or
// from a synthetic test buffer. Byte rows are read with memcpy, so the code
// makes no assumption about alignment.
//
// Routing math (params: NORMALIZED_SIGMOID renorm, router_bias_space="score",
// 512 experts, top-10, routed_scale 3.16, 1 shared expert). See REPORT-router.md.
//
//   logit_i = gate.weight[i, :] . h              gate.weight BF16 [512, 3072]
//   s_i     = sigmoid(logit_i)                   unbiased affinity in (0, 1)
//   sel_i   = s_i + router_biases[i]             load-balancing bias in SCORE space
//   topk    = k experts with the largest sel_i   ties -> lower expert id first
//   w_i     = s_i / sum_{j in topk} s_j          renormalize the UNBIASED s over top-k
//
// The bias only steers selection; it never enters the mixing weights. This is
// the DeepSeek-V3 aux-loss-free convention, and "bias in score space" means it is
// added after the sigmoid. select_experts() returns weights that sum to 1;
// routed_scale is applied at the combine step (RouteResult::routed_scale).
// All of the above matches the reference (REPORT-crosscheck.md, router section:
// vLLM ML5 moe.py sigmoid_bias_routing / _sigmoid_bias_topk_kernel).
//
// Combine contract (reference ML5 MistralLatentMoE.forward + decoder layer). The
// routed experts run in a LATENT space, and the router reads the block's
// shortcut input, not the FFN input:
//   u       = shortcut_moe_pre_norm(shortcut read of the block input)
//   logit   = gate.weight . u                    (h above is this u)
//   r       = routed_scale * sum_{i in topk} w_i * E_i(routed_expert_down_proj u)
//   routed  = routed_expert_up_proj(routed_expert_norm(r))   RMSNorm over latent
//   shared  = shared_experts(ffn_norm(ffn read))             weight 1, ungated
//   update  = shared + routed
// routed_scale must therefore scale r BEFORE routed_expert_norm. The reference
// folds it into the top-k weights. Since the RMSNorm follows, it only acts
// through the norm's eps. Applying it after the up-projection would be wrong by
// a factor of 3.16.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace nemo {
namespace router {

// (expert id, normalized weight), in selection order: biased score descending,
// expert id ascending on ties.
using Selection = std::vector<std::pair<int, float>>;

// BF16 -> F32 is exact: bf16 is the top 16 bits of an IEEE f32.
inline float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}
// F32 -> BF16, round-to-nearest-even; NaN stays a quiet NaN. (Used by tests and oracles.)
uint16_t f32_to_bf16(float f);
// Little-endian 2-/4-byte loads from an arbitrary (possibly unaligned) byte pointer.
float load_bf16(const uint8_t* p);
float load_f32(const uint8_t* p);

float sigmoid(float x);

enum class BiasSpace {
    Score,  // sel = sigmoid(logit) + b     <- params: router_bias_space = "score"
    Logit,  // sel = sigmoid(logit + b)     (alternative reading, for A/B against the reference)
};

struct RouterParams {
    int n_experts = 512;
    int top_k = 10;
    float routed_scale = 3.16f;
    BiasSpace bias_space = BiasSpace::Score;
};

// Core selection on f32 logits. biases may be null (treated as zero).
// k is clamped to [0, n]. Weights are renormalized over the selected k and sum to 1.
// If every selected s_i underflows to 0, the weights fall back to uniform 1/k.
Selection select_experts_f32(const float* logits, const float* biases, size_t n, int k = 10,
                             BiasSpace space = BiasSpace::Score);

// Raw-byte entry point: gate_row = n BF16 router logits (2*n bytes, one token's
// row of gate output), biases = n F32 values (4*n bytes, `router_biases`) or null.
Selection select_experts(const uint8_t* gate_row_bf16, const uint8_t* biases_f32, size_t n,
                         int k = 10, BiasSpace space = BiasSpace::Score);

// Router logits: out[e] = sum_d bf16(gate_w[e, d]) * x[d], gate_w row-major BF16
// [n_experts, dim] (raw bytes), f32 accumulation. CPU reference only; the
// engine computes this matvec on the GPU.
void router_logits(const uint8_t* gate_w_bf16, const float* x, size_t n_experts, size_t dim,
                   float* out);

struct RouteResult {
    Selection experts;          // normalized weights, sum to 1
    float routed_scale = 1.0f;  // multiply the LATENT routed sum by this, before routed_expert_norm
    float shared_weight = 1.0f; // shared expert: always on, ungated (confirmed, REPORT-crosscheck.md)
};

// Full path for one token: logits from gate.weight, then select.
RouteResult route(const uint8_t* gate_w_bf16, const float* x, size_t dim,
                  const uint8_t* biases_f32, const RouterParams& p);

// Selective prefetch (perf-prefetch-mtp round). votes[e] = how many tokens of a chunk put
// expert e in their (predicted) selection. Returns, in ascending expert id, the experts with
// votes >= max(1, min_votes); with top_b > 0 and more of them than top_b, only the top_b by
// votes (ties -> lower expert id first, so the result is deterministic). min_votes <= 1 and
// top_b == 0 give the plain union (every expert with a vote).
std::vector<int> vote_select(const std::vector<uint32_t>& votes, int min_votes, int top_b);

// Vote-ordered prefetch (perf2-prefetch-budget round). The same selection as vote_select, but
// ordered by votes DESCENDING (ties -> lower expert id first), so a FIFO prefetch queue and a
// read budget (ExpertArena::prefetch with max_reads) take the likeliest experts first.
// Deterministic; as a set it equals vote_select(votes, min_votes, top_b).
std::vector<int> vote_select_ranked(const std::vector<uint32_t>& votes, int min_votes, int top_b);

}  // namespace router
}  // namespace nemo
