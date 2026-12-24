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
//   seq[L-1], d_1..d_k (NemoModel::rollback_verify: only the GDP recurrences are re-run,
//   over the projections the verify forward captured). If k == n, keep the post-verify state.
//   The MTP head's own state (its attention layer's KV) follows the same rule in the
//   same SpecSession::commit() (draft side after target side).
#pragma once
#include <cstdint>
#include <memory>
#include <vector>

#include "core/sampler.hpp"

namespace nemo {

constexpr int kMtpDepth = 3;                   // the MTP head's native depth (params mtp.depth)
constexpr int kMaxDraft = 8;                   // any drafter (MTP <= kMtpDepth; prompt lookup <= kMaxDraft)

struct DraftProposal {
    int n = 0;                                 // 0..kMaxDraft (0: a plain step through the verifier)
    int32_t tokens[kMaxDraft] = {};
    const float* q[kMaxDraft] = {};            // processed draft distributions [V] (one-hot for lookup)
};

struct VerifyResult {
    int n_drafted = 0;
    int n_accepted = 0;                        // k: accepted prefix of the drafts
    int n_tokens = 0;                          // k + 1 emitted tokens
    int32_t tokens[kMaxDraft + 1] = {};        // d_1..d_k, then correction/bonus
    bool all_accepted = false;                 // k == n (bonus token emitted)
};

// Prompt-lookup (n-gram) drafting (spec-decode round, REPORT-spec-decode.md): no model. Find
// the most recent earlier occurrence of the longest suffix n-gram of seq (n from max_ngram
// down to min_ngram) and propose the tokens that followed it, up to max_n (never past the end
// of seq). Returns the draft length (0: no match). The draft is a deterministic proposal: its
// q is one-hot, so speculative_verify accepts d_i with probability p_i(d_i) and on rejection
// samples p_i with d_i removed -- exact target-only sampling (greedy: accept iff argmax).
int lookup_draft(const std::vector<int32_t>& seq, int max_n, int max_ngram, int min_ngram, int32_t* out,
                 int* out_matched_ngram = nullptr, int* out_match_end = nullptr);

// Core decision. p[0..d.n] are the n+1 target distributions, d.q[0..d.n) the drafts'.
// `residual` is reusable scratch of V floats.
// p_ids (optional): p_ids[i] = the ascending candidate ids of p[i] (sampler_probs_ids: every id
// outside the list has p = 0), or null for a dense row. The residual max(0, p - q) and both draws
// then visit those ids only: the skipped entries are zeros, so the tokens and the randomness
// consumed are those of the dense scans, bit for bit.
VerifyResult speculative_verify(const DraftProposal& d, const float* const* p, int V, Rng& rng,
                                std::vector<float>& residual, const std::vector<int>* const* p_ids = nullptr);

struct MtpStats {
    uint64_t steps = 0;
    uint64_t drafted = 0;                      // sum n
    uint64_t accepted = 0;                     // sum k
    uint64_t emitted = 0;                      // sum (k + 1)
    uint64_t all_accept_steps = 0;             // steps with k == n and n > 0
    uint64_t zero_accept_steps = 0;            // steps with k == 0 and n > 0
    uint64_t drafted_at[kMaxDraft] = {};       // drafts examined at depth i
    uint64_t accepted_at[kMaxDraft] = {};      // accepted at depth i
    uint64_t accept_len_hist[kMaxDraft + 1] = {};  // histogram of k
    uint64_t empty_steps = 0;                  // steps with no draft (n == 0: a plain step)

    void add(const VerifyResult& r);
    double acceptance_rate() const { return drafted ? double(accepted) / double(drafted) : 0.0; }
    double tokens_per_step() const { return steps ? double(emitted) / double(steps) : 0.0; }
    // P(accept at depth i | depth i examined)
    double acceptance_at(int i) const {
        return drafted_at[i] ? double(accepted_at[i]) / double(drafted_at[i]) : 0.0;
    }
};

// =====================================================================================
// ONE speculative-session interface (metal-wiring round, REPORT-orchestrator F7).
// =====================================================================================
// Before: DraftProvider::commit and TargetVerifier::commit had the same signature, so one
// class (the MTP head lives in the same model as the target) could not implement both;
// the orchestrator needed two inner adapter objects. Now MtpDecoder drives exactly one
// object through three calls per step:
//   propose(seq, max_n, out)   draft side: fill up to max_n tokens + their q distributions
//                              (pointers valid until the next propose()). seq = committed
//                              sequence; its last token is not forwarded yet.
//   verify(seq, d, p_out)      target side: one forward over [seq.back(), d_1..d_n];
//                              n+1 distribution pointers (valid until the next verify()).
//   commit(seq_after, r)       called once after the decision with the updated sequence;
//                              performs ALL rollback (target caches, then draft caches --
//                              see the cache rollback contract above).
class SpecSession {
public:
    virtual ~SpecSession() = default;
    virtual void propose(const std::vector<int32_t>& seq, int max_n, DraftProposal& out) = 0;
    virtual void verify(const std::vector<int32_t>& seq, const DraftProposal& d, const float** p_out) = 0;
    // Candidate ids of the last verify()'s d.n + 1 distributions (speculative_verify's p_ids);
    // null: dense rows.
    virtual const std::vector<int>* const* verify_ids() const { return nullptr; }
    virtual void commit(const std::vector<int32_t>& seq_after, const VerifyResult& r) = 0;
};

// Optional role halves, for composing an independent drafter with an independent target
// (oracle drafters, mock targets in tests). Their rollback hooks have DISTINCT names, so a
// single class may implement both halves and SpecSession at once (NemoModel's MtpSession).
class DraftProvider {
public:
    virtual ~DraftProvider() = default;
    virtual void propose(const std::vector<int32_t>& seq, int max_n, DraftProposal& out) = 0;
    // Draft-side rollback hook. Default: nothing.
    virtual void commit_draft(const std::vector<int32_t>& /*seq_after*/, const VerifyResult& /*r*/) {}
};

class TargetVerifier {
public:
    virtual ~TargetVerifier() = default;
    virtual void verify(const std::vector<int32_t>& seq, const DraftProposal& d, const float** p_out) = 0;
    virtual const std::vector<int>* const* verify_ids() const { return nullptr; }   // == SpecSession::verify_ids
    // Target-side rollback (see the cache rollback contract above).
    virtual void commit_target(const std::vector<int32_t>& seq_after, const VerifyResult& r) = 0;
};

// SpecSession from two halves; commit = commit_target then commit_draft.
class ComposedSession final : public SpecSession {
public:
    ComposedSession(DraftProvider& d, TargetVerifier& t) : d_(d), t_(t) {}
    void propose(const std::vector<int32_t>& seq, int max_n, DraftProposal& out) override { d_.propose(seq, max_n, out); }
    void verify(const std::vector<int32_t>& seq, const DraftProposal& d, const float** p_out) override { t_.verify(seq, d, p_out); }
    const std::vector<int>* const* verify_ids() const override { return t_.verify_ids(); }
    void commit(const std::vector<int32_t>& seq_after, const VerifyResult& r) override {
        t_.commit_target(seq_after, r);
        d_.commit_draft(seq_after, r);
    }

private:
    DraftProvider& d_;
    TargetVerifier& t_;
};

class MtpDecoder {
public:
    // depth: max drafts per step, 0..kMaxDraft (the session may propose fewer, even 0).
    MtpDecoder(SpecSession& session, int vocab, uint64_t seed, int depth = kMtpDepth);
    // Convenience: drive two independent halves through an owned ComposedSession.
    MtpDecoder(DraftProvider& draft, TargetVerifier& target, int vocab, uint64_t seed,
               int depth = kMtpDepth);
    // One speculative step: appends 1..depth+1 tokens to seq and returns the count.
    int step(std::vector<int32_t>& seq);
    const MtpStats& stats() const { return stats_; }
    const VerifyResult& last() const { return last_; }
    Rng& rng() { return rng_; }

private:
    std::unique_ptr<ComposedSession> owned_;
    SpecSession& s_;
    int V_, depth_;
    Rng rng_;
    MtpStats stats_;
    VerifyResult last_;
    std::vector<float> residual_;
};

}  // namespace nemo
