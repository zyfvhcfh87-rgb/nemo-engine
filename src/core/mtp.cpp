#include "core/mtp.hpp"

#include <algorithm>
#include <stdexcept>

namespace nemo {

VerifyResult speculative_verify(const DraftProposal& d, const float* const* p, int V, Rng& rng,
                                std::vector<float>& residual, const std::vector<int>* const* p_ids) {
    if (d.n < 0 || d.n > kMaxDraft || V <= 0 || !p) throw std::invalid_argument("speculative_verify: bad args");
    auto draw = [&](const float* probs, const std::vector<int>* ids) {
        const double u = rng.uniform();
        return ids ? sample_from_probs_ids(probs, *ids, u) : sample_from_probs(probs, V, u);
    };
    VerifyResult r;
    r.n_drafted = d.n;
    for (int i = 0; i < d.n; ++i) {
        const int32_t tok = d.tokens[i];
        if (tok < 0 || tok >= V || !d.q[i] || !p[i]) throw std::invalid_argument("speculative_verify: bad draft");
        const double pt = p[i][tok], qt = d.q[i][tok];
        const double ratio = qt > 0.0 ? std::min(1.0, pt / qt) : (pt > 0.0 ? 1.0 : 0.0);
        const double u = rng.uniform();
        if (u < ratio) {
            r.tokens[r.n_accepted++] = tok;
            continue;
        }
        // Reject: sample from norm(max(0, p_i - q_i)).
        residual.resize(size_t(V));
        double mass = 0.0;
        auto visit = [&](int x) {
            float v = p[i][x] - d.q[i][x];
            residual[size_t(x)] = v > 0.f ? v : 0.f;
            mass += residual[size_t(x)];
        };
        const std::vector<int>* ids = p_ids ? p_ids[i] : nullptr;   // the draw reads these ids only
        if (ids)
            for (int x : *ids) visit(x);
        else
            for (int x = 0; x < V; ++x) visit(x);
        r.tokens[r.n_accepted] = draw(mass > 0.0 ? residual.data() : p[i], ids);
        r.n_tokens = r.n_accepted + 1;
        return r;
    }
    if (!p[d.n]) throw std::invalid_argument("speculative_verify: missing bonus distribution");
    r.tokens[d.n] = draw(p[d.n], p_ids ? p_ids[d.n] : nullptr);
    r.n_tokens = d.n + 1;
    r.all_accepted = true;
    return r;
}

void MtpStats::add(const VerifyResult& r) {
    ++steps;
    drafted += uint64_t(r.n_drafted);
    accepted += uint64_t(r.n_accepted);
    emitted += uint64_t(r.n_tokens);
    if (r.n_drafted > 0 && r.n_accepted == r.n_drafted) ++all_accept_steps;
    if (r.n_drafted > 0 && r.n_accepted == 0) ++zero_accept_steps;
    if (r.n_drafted == 0) ++empty_steps;
    // Depth i is examined iff all earlier drafts were accepted.
    const int examined = std::min(r.n_drafted, r.n_accepted + 1);
    for (int i = 0; i < examined; ++i) ++drafted_at[i];
    for (int i = 0; i < r.n_accepted; ++i) ++accepted_at[i];
    ++accept_len_hist[r.n_accepted];
}

int lookup_draft(const std::vector<int32_t>& seq, int max_n, int max_ngram, int min_ngram, int32_t* out,
                 int* out_matched_ngram, int* out_match_end) {
    const int L = int(seq.size());
    max_n = std::min(max_n, kMaxDraft);
    if (max_n <= 0 || min_ngram < 1 || max_ngram < min_ngram) return 0;
    for (int g = std::min(max_ngram, L - 1); g >= min_ngram; --g) {
        const int32_t* suf = seq.data() + (L - g);
        // most recent earlier occurrence: its end e (exclusive) < L, so >= 1 token follows it
        for (int e = L - 1; e >= g; --e) {
            if (!std::equal(suf, suf + g, seq.data() + (e - g))) continue;
            const int n = std::min(max_n, L - e);
            std::copy(seq.data() + e, seq.data() + e + n, out);
            if (out_matched_ngram) *out_matched_ngram = g;
            if (out_match_end) *out_match_end = e;
            return n;
        }
    }
    if (out_matched_ngram) *out_matched_ngram = 0;
    return 0;
}

MtpDecoder::MtpDecoder(SpecSession& session, int vocab, uint64_t seed, int depth)
    : s_(session), V_(vocab), depth_(depth), rng_(seed) {
    if (vocab <= 0 || depth < 0 || depth > kMaxDraft) throw std::invalid_argument("MtpDecoder: bad config");
}

MtpDecoder::MtpDecoder(DraftProvider& draft, TargetVerifier& target, int vocab, uint64_t seed, int depth)
    : owned_(std::make_unique<ComposedSession>(draft, target)), s_(*owned_), V_(vocab), depth_(depth), rng_(seed) {
    if (vocab <= 0 || depth < 0 || depth > kMaxDraft) throw std::invalid_argument("MtpDecoder: bad config");
}

int MtpDecoder::step(std::vector<int32_t>& seq) {
    if (seq.empty()) throw std::invalid_argument("MtpDecoder: empty sequence (need a last token)");
    DraftProposal d;
    s_.propose(seq, depth_, d);
    if (d.n < 0 || d.n > depth_) throw std::logic_error("MtpDecoder: provider returned too many drafts");
    const float* p[kMaxDraft + 1] = {};
    s_.verify(seq, d, p);
    last_ = speculative_verify(d, p, V_, rng_, residual_, s_.verify_ids());
    seq.insert(seq.end(), last_.tokens, last_.tokens + last_.n_tokens);
    stats_.add(last_);
    s_.commit(seq, last_);
    return last_.n_tokens;
}

}  // namespace nemo
