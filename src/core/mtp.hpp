// MTP self-speculative decoding: draft (native MTP head, depth 3) -> verify against
// the target forward -> accept/reject with the speculative-sampling correction.
//
// Algorithm (Leviathan et al. 2023 / Chen et al. 2023), one step:
//   The committed sequence is seq[0..L). Its last token seq[L-1] has been sampled
//   but not forwarded yet: the caches hold rows for positions [0, L-1).
//   1. Draft: provider proposes n <= depth tokens d_1..d_n. Each d_i is sampled
//      from q_i, the provider's processed distribution (sampler_probs with the
//      same SamplerParams as the target).
//   2. Verify: one target forward over [seq[L-1], d_1, .., d_n] at positions
//      L-1 .. L-1+n gives n+1 processed distributions p_1..p_{n+1}. p_i is the
//      distribution of the token at position L-1+i.
//   3. For i = 1..n: draw u_i. Accept d_i iff u_i < min(1, p_i(d_i) / q_i(d_i))
//      (q_i(d_i) == 0: accept iff p_i(d_i) > 0). On the first rejection, draw u
//      and emit a sample from the residual norm(max(0, p_i - q_i)). If the
//      residual has no mass (only possible from rounding), use p_i. Stop there.
//   4. If all n were accepted, draw u and emit a bonus sample from p_{n+1}.
//   So a step emits k accepted drafts + 1 token, k in [0, n]. The emitted
//   sequence is distributed exactly as target-only sampling.
//
// Randomness contract (the brute-force test relies on it): one Rng::uniform()
// per examined draft, in order, plus exactly one more for the correction or
// bonus draw. Draws use sample_from_probs (token-id-order inverse CDF). Greedy
// (temperature 0) needs no special case: p and q are one-hot, so the rule reduces
// to "accept iff d_i == argmax p_i, else emit argmax p_i".
//
// Cache rollback contract (orchestrator; see the integration test):
//   The verify forward appends n+1 rows per DSA layer (KV + indexer) at positions
//   L-1 .. L-1+n. With k drafts accepted, rows L-1 .. L-1+k are valid, because
//   their inputs were seq[L-1], d_1..d_k. Rows from L+k on are rejected drafts:
//       kv.truncate(slot, L + k); indexer.truncate(slot, L + k);
//   The new last token (correction/bonus) is not forwarded yet. That keeps the
//   invariant "caches hold L'-1 rows" for the new length L' = L + k + 1.
//   GDP state cannot be truncated. Snapshot before verify (GdpStateStore::copy to
//   a scratch slot). If k < n, restore it and re-advance over the k+1 inputs
//   seq[L-1], d_1..d_k. If k == n, keep the post-verify state.
//   The MTP head's own state (its attention layer's KV) follows the same rule via
//   DraftProvider::commit().
#pragma once
#include <cstdint>
#include <vector>

#include "core/sampler.hpp"

namespace nemo {

constexpr int kMtpDepth = 3;

struct DraftProposal {
    int n = 0;                                 // 0..kMtpDepth
    int32_t tokens[kMtpDepth] = {};
    const float* q[kMtpDepth] = {};            // processed draft distributions [V]
};

struct VerifyResult {
    int n_drafted = 0;
    int n_accepted = 0;                        // k: accepted prefix of the drafts
    int n_tokens = 0;                          // k + 1 emitted tokens
    int32_t tokens[kMtpDepth + 1] = {};        // d_1..d_k, then correction/bonus
    bool all_accepted = false;                 // k == n (bonus token emitted)
};

// Core decision. p[0..d.n] are the n+1 target distributions, d.q[0..d.n) the drafts'.
// `residual` is reusable scratch of V floats.
VerifyResult speculative_verify(const DraftProposal& d, const float* const* p, int V, Rng& rng,
                                std::vector<float>& residual);

struct MtpStats {
    uint64_t steps = 0;
    uint64_t drafted = 0;                      // sum n
    uint64_t accepted = 0;                     // sum k
    uint64_t emitted = 0;                      // sum (k + 1)
    uint64_t all_accept_steps = 0;             // steps with k == n and n > 0
    uint64_t zero_accept_steps = 0;            // steps with k == 0 and n > 0
    uint64_t drafted_at[kMtpDepth] = {};       // drafts examined at depth i
    uint64_t accepted_at[kMtpDepth] = {};      // accepted at depth i
    uint64_t accept_len_hist[kMtpDepth + 1] = {};  // histogram of k

    void add(const VerifyResult& r);
    double acceptance_rate() const { return drafted ? double(accepted) / double(drafted) : 0.0; }
    double tokens_per_step() const { return steps ? double(emitted) / double(steps) : 0.0; }
    // P(accept at depth i | depth i examined)
    double acceptance_at(int i) const {
        return drafted_at[i] ? double(accepted_at[i]) / double(drafted_at[i]) : 0.0;
    }
};

// Draft side (the native MTP head). propose() fills up to max_n tokens with their
// q distributions. The pointers must stay valid until the next propose().
// seq = committed sequence; its last token is not forwarded yet.
class DraftProvider {
public:
    virtual ~DraftProvider() = default;
    virtual void propose(const std::vector<int32_t>& seq, int max_n, DraftProposal& out) = 0;
    // Called once per step after the decision (rollback hook). Default: nothing.
    virtual void commit(const std::vector<int32_t>& /*seq_after*/, const VerifyResult& /*r*/) {}
};

// Target side: one forward over [seq.back(), d_1..d_n]. Writes n+1 distribution
// pointers into p_out (valid until the next verify()).
class TargetVerifier {
public:
    virtual ~TargetVerifier() = default;
    virtual void verify(const std::vector<int32_t>& seq, const DraftProposal& d, const float** p_out) = 0;
    // Called after the decision with the updated sequence. Does cache rollback (see above).
    virtual void commit(const std::vector<int32_t>& seq_after, const VerifyResult& r) = 0;
};

class MtpDecoder {
public:
    MtpDecoder(DraftProvider& draft, TargetVerifier& target, int vocab, uint64_t seed,
               int depth = kMtpDepth);
    // One speculative step: appends 1..depth+1 tokens to seq and returns the count.
    int step(std::vector<int32_t>& seq);
    const MtpStats& stats() const { return stats_; }
    const VerifyResult& last() const { return last_; }
    Rng& rng() { return rng_; }

private:
    DraftProvider& draft_;
    TargetVerifier& target_;
    int V_, depth_;
    Rng rng_;
    MtpStats stats_;
    VerifyResult last_;
    std::vector<float> residual_;
};

}  // namespace nemo
