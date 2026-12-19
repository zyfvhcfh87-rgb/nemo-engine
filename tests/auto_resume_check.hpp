// Prefix resume for --spec auto (perf-prefix-auto, docs/reports/REPORT-perf-prefix-auto.md),
// shared by tests/test_orchestrator.cpp (CPU) and tests/test_metal_equiv.cpp (Metal).
//
// AutoSession::start(prompt, first, reuse, logits) resumes from a slot that already holds
// prompt[0, reuse) -- the state the serve / chat Generator keeps between requests -- instead
// of resetting it and re-prefilling everything. Every check compares a resumed slot (0)
// with a fresh AutoSession::start of the same prompt on slot 1, BITWISE: first-token
// logits, KV / indexer / GDP caches, MTP KV + indexer rows, last hidden, and the transcript
// of the decode that follows (same seeds -> same session decisions, so any divergence in
// the resumed state shows up). Cases:
//   a  strict extension (Generator path a): the previous request decoded past its prompt,
//      its session's deferred MTP rows are parked (take_pending) and appended before the
//      resume -- greedy and sampled (per-seed determinism);
//   b  rollback to a prefix snapshot (path b): snapshot_prefix right after the previous
//      prefill, speculative verifies in between (they overwrite the scratch GDP bank), then
//      truncate + restore_prefix + MTP rows to L-1; a negative control restores the scratch
//      bank instead and must differ; regenerate (reuse == |prompt|) samples from the kept
//      logits and leaves the fresh state;
//   i  an interrupt thrown at forward_end inside a resumed prefill (serve cancel): the
//      completed chunk's MTP rows are still appended, and resuming from the interrupted
//      position again == fresh (needs `stop`, an observer the model was built with);
//   x  contract violations (position / MTP rows not covering the prefix) throw.
// The model needs n_slots >= 2 and EngineConfig::gdp_prefix_bank. Leaves slots 0 and 1 reset.
#pragma once

#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/model.hpp"
#include "core/sampler.hpp"
#include "mtp_append_check.hpp"

namespace nemo {

// Throws once at the end of the first forward on `slot` that reaches position `at` (like
// the serve Tracer's stop hook: after the forward completed).
struct StopAtObserver : ForwardObserver {
    int slot = 0;
    int64_t at = -1;   // -1: disarmed
    void forward_end(int s, int64_t p0, int n, double) override {
        if (at >= 0 && s == slot && p0 + n >= at) {
            at = -1;
            throw std::runtime_error("StopAtObserver: interrupted");
        }
    }
};

namespace auto_resume_detail {

// Drafting-heavy session (cooldown 8, min n-gram 1, depth-2 gates open): verifies, rollbacks
// and deferred MTP rows all happen within a few steps on the synthetic models.
inline std::unique_ptr<AutoSession> make(NemoModel& m, int slot, const SamplerParams& sp, uint64_t seed) {
    return std::make_unique<AutoSession>(m, slot, sp, seed + 7, seed, 6, 3, 1, 8, 0.01f, 0.0f, 0.0f);
}

// Commit a session's deferred MTP rows (the decode leaves some queued).
inline void settle(NemoModel& m, AutoSession& s, int slot) {
    std::vector<float> h;
    std::vector<int32_t> t;
    s.take_pending(h, t);
    if (!t.empty()) m.mtp_append(slot, h.data(), t.data(), int(t.size()));
}

// Slot a == slot b at forwarded length L (pos, main caches, L-1 MTP rows, last hidden).
inline bool same_state(const NemoModel& m, int a, int b, int64_t L) {
    return m.pos(a) == L && m.pos(b) == L && main_caches_equal(m, a, b, L) &&
           (!m.has_mtp() || (m.mtp_len(a) == L - 1 && m.mtp_len(b) == L - 1 && mtp_rows_equal(m, a, b, L - 1))) &&
           m.last_hidden(a) == m.last_hidden(b);
}

inline bool bitwise(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct Run {
    std::vector<int32_t> seq;
    std::vector<float> first_logits;
    bool start_state = false, end_state = false;
};

// Resumed session on slot 0 (state already at `reuse`) vs a fresh one on slot 1: start
// prompt, compare, decode both to |prompt| + n_dec tokens, compare again. ckpt: the resumed
// start's prefix-checkpoint plan (perf2-ckpt-auto); the fresh start never has one.
inline Run resume_vs_fresh(NemoModel& m, const std::vector<int32_t>& prompt, size_t reuse, const SamplerParams& sp,
                           uint64_t seed, int n_dec, const float* logits, Run* fresh_out,
                           const CkptPrefillPlan* ckpt = nullptr) {
    Run r, f;
    auto sr = make(m, 0, sp, seed);
    Sampler first_r(sp, seed + 3), plain_r(sp, seed + 4);
    r.seq = sr->start(prompt, first_r, reuse, logits, ckpt);
    r.first_logits = m.last_logits();
    m.reset(1);
    auto sf = make(m, 1, sp, seed);
    Sampler first_f(sp, seed + 3), plain_f(sp, seed + 4);
    f.seq = sf->start(prompt, first_f);
    f.first_logits = m.last_logits();
    r.start_state = f.start_state = same_state(m, 0, 1, int64_t(prompt.size()));
    const size_t end = prompt.size() + size_t(n_dec);
    while (r.seq.size() < end) sr->step(r.seq, plain_r);
    while (f.seq.size() < end) sf->step(f.seq, plain_f);
    settle(m, *sr, 0);
    settle(m, *sf, 1);
    r.end_state = f.end_state = r.seq.size() == f.seq.size() && same_state(m, 0, 1, int64_t(r.seq.size()) - 1);
    if (fresh_out) *fresh_out = f;
    return r;
}

}  // namespace auto_resume_detail

inline bool auto_resume_matches_fresh(NemoModel& m, const std::vector<int32_t>& p1, const std::vector<int32_t>& tail,
                                      StopAtObserver* stop = nullptr) {
    using namespace auto_resume_detail;
    if (m.config().n_slots < 2 || !m.prefix_snapshots()) throw std::logic_error("auto_resume_matches_fresh: needs 2 slots + prefix bank");
    const SamplerParams greedy{0.f, 1.f, 0.f}, sampled;
    const int chunk = m.config().prefill_chunk;
    const int n_dec = 16;
    bool all = true;

    // ---- a: strict extension, previous decode's deferred rows parked -------------------
    // Previous request on slot 0: prefill p1, decode, park the session's deferred rows. The
    // slot then holds seq[0, L-1); the next prompt = that + tail.
    auto previous = [&](const SamplerParams& sp, uint64_t seed, size_t extra, std::vector<float>& ph, std::vector<int32_t>& pt,
                        uint64_t* drafted) {
        m.reset(0);
        auto s = make(m, 0, sp, seed);
        Sampler f(sp, seed + 1), pl(sp, seed + 2);
        std::vector<int32_t> seq = s->start(p1, f);
        while (seq.size() < p1.size() + extra) s->step(seq, pl);
        s->take_pending(ph, pt);
        if (drafted) *drafted = s->stats().drafted;
        return std::vector<int32_t>(seq.begin(), seq.end() - 1);   // forwarded
    };
    size_t parked_rows = 0, prefix_len = 0;
    auto case_a = [&](const SamplerParams& sp, uint64_t seed, Run* fresh) {
        std::vector<float> ph;
        std::vector<int32_t> pt;
        const std::vector<int32_t> fwd = previous(sp, seed, 9, ph, pt, nullptr);
        parked_rows = pt.size();
        prefix_len = fwd.size();
        bool ok = m.pos(0) == int64_t(fwd.size()) && (!m.has_mtp() || m.mtp_len(0) + int64_t(pt.size()) == int64_t(fwd.size()) - 1);
        if (m.has_mtp() && !pt.empty()) m.mtp_append(0, ph.data(), pt.data(), int(pt.size()));   // Generator path a
        std::vector<int32_t> P2 = fwd;
        P2.insert(P2.end(), tail.begin(), tail.end());
        Run r = resume_vs_fresh(m, P2, fwd.size(), sp, seed + 100, n_dec, nullptr, fresh);
        ok = ok && r.start_state && r.end_state && bitwise(r.first_logits, fresh->first_logits) && r.seq == fresh->seq;
        return std::make_pair(ok, r);
    };
    Run fa;
    const auto ga = case_a(greedy, 21, &fa);
    all = all && ga.first;
    std::printf("    auto resume a (greedy; %zu-token prefix incl. %zu decoded, %zu parked MTP rows, %zu-token tail, chunk %d):\n"
                "      first logits %s, caches+MTP rows+hidden %s fresh; %d-token decode transcript %s, end state %s\n",
                prefix_len, prefix_len - p1.size(), parked_rows, tail.size(), chunk, bitwise(ga.second.first_logits, fa.first_logits) ? "bitwise ==" : "DIFFER",
                ga.second.start_state ? "bitwise ==" : "DIFFER from", n_dec, ga.second.seq == fa.seq ? "== fresh" : "!= FRESH",
                ga.second.end_state ? "bitwise == fresh" : "DIFFERS");
    // sampled: per-seed determinism through the resume; another seed differs
    Run fs1, fs2;
    const auto s1 = case_a(sampled, 42, &fs1);
    const auto s2 = case_a(sampled, 43, &fs2);
    const bool sampled_ok = s1.first && s2.first && s1.second.seq != s2.second.seq;
    all = all && sampled_ok;
    std::printf("    auto resume a (sampled): seed 42 resumed == fresh (%zu tok) %s, seed 43 resumed == fresh %s, seeds differ %s\n",
                s1.second.seq.size(), s1.first ? "yes" : "NO", s2.first ? "yes" : "NO", s1.second.seq != s2.second.seq ? "yes" : "NO");

    // ---- b: rollback to a prefix snapshot after speculative verifies --------------------
    std::vector<int32_t> P2 = p1;
    P2.insert(P2.end(), tail.begin(), tail.end());
    const int64_t L = int64_t(p1.size());
    auto prev_b = [&](bool use_prefix_bank, uint64_t* drafted, std::vector<float>* lg_snap) {
        m.reset(0);
        auto s = make(m, 0, greedy, 31);
        Sampler f(greedy, 32), pl(greedy, 33);
        std::vector<int32_t> seq = s->start(p1, f);
        if (use_prefix_bank) m.snapshot_prefix(0);
        else m.snapshot_gdp(0);
        if (lg_snap) *lg_snap = m.last_logits();
        while (seq.size() < p1.size() + 14) s->step(seq, pl);   // verifies overwrite the scratch bank
        if (drafted) *drafted = s->stats().drafted;
        std::vector<float> ph;
        std::vector<int32_t> pt;
        s->take_pending(ph, pt);   // past L: dropped
        m.truncate(0, L);
        if (use_prefix_bank) m.restore_prefix(0);
        else m.restore_gdp(0);
        if (m.has_mtp()) m.mtp_truncate(0, L - 1);
    };
    uint64_t drafted_b = 0;
    std::vector<float> lg_snap;
    prev_b(true, &drafted_b, &lg_snap);
    Run fb;
    const Run rb = resume_vs_fresh(m, P2, size_t(L), greedy, 77, n_dec, nullptr, &fb);
    const bool b_ok = drafted_b > 0 && rb.start_state && rb.end_state && bitwise(rb.first_logits, fb.first_logits) && rb.seq == fb.seq;
    all = all && b_ok;
    // negative control: the scratch bank (snapshot_gdp) after the same verifies is stale
    prev_b(false, nullptr, nullptr);
    Run fbad;
    const Run rbad = resume_vs_fresh(m, P2, size_t(L), greedy, 77, 0, nullptr, &fbad);
    const bool scratch_stale = !bitwise(rbad.first_logits, fbad.first_logits) && !rbad.start_state;
    all = all && scratch_stale;
    // regenerate: same prompt, reuse == |prompt|, the kept logits
    prev_b(true, nullptr, nullptr);
    Run fr;
    const Run rr = resume_vs_fresh(m, p1, size_t(L), greedy, 88, n_dec, lg_snap.data(), &fr);
    const bool regen_ok = rr.start_state && rr.end_state && bitwise(lg_snap, fr.first_logits) && rr.seq == fr.seq;
    all = all && regen_ok;
    std::printf("    auto resume b (rollback to the prefix snapshot after %llu drafted tokens): first logits %s, caches+MTP rows+hidden\n"
                "      %s fresh, transcript %s; scratch-bank restore instead: %s; regenerate from kept logits: %s\n",
                (unsigned long long)drafted_b, bitwise(rb.first_logits, fb.first_logits) ? "bitwise ==" : "DIFFER",
                rb.start_state ? "bitwise ==" : "DIFFER from", rb.seq == fb.seq && rb.end_state ? "== fresh" : "!= FRESH",
                scratch_stale ? "differs (stale, as expected)" : "DOES NOT DIFFER", regen_ok ? "== fresh" : "!= FRESH");

    // ---- i: interrupt inside a resumed prefill, then resume from where it stopped --------
    if (stop) {
        std::vector<float> ph;
        std::vector<int32_t> pt;
        const std::vector<int32_t> fwd = previous(greedy, 51, 5, ph, pt, nullptr);
        if (m.has_mtp() && !pt.empty()) m.mtp_append(0, ph.data(), pt.data(), int(pt.size()));
        std::vector<int32_t> P3 = fwd;
        P3.insert(P3.end(), tail.begin(), tail.end());
        const int64_t R = int64_t(fwd.size()), at = R + int64_t(chunk) + 1;   // inside the 2nd tail chunk
        bool threw = false;
        {
            auto s = make(m, 0, greedy, 52);
            Sampler f(greedy, 1);
            stop->slot = 0;
            stop->at = at;
            try {
                s->start(P3, f, size_t(R));
            } catch (const std::runtime_error&) {
                threw = true;
            }
            stop->at = -1;
        }
        const int64_t p = m.pos(0), rows = m.has_mtp() ? m.mtp_len(0) : 0;
        const bool rows_cover = !m.has_mtp() || rows >= p - 1;
        Run fi;
        const Run ri = resume_vs_fresh(m, P3, size_t(p), greedy, 53, n_dec, nullptr, &fi);
        const bool i_ok = threw && p > R && p < int64_t(P3.size()) && rows_cover && ri.start_state && ri.end_state &&
                          bitwise(ri.first_logits, fi.first_logits) && ri.seq == fi.seq;
        all = all && i_ok;
        std::printf("    auto resume after an interrupt (stop at forward_end, pos %lld of %zu, MTP rows %lld): rows cover the\n"
                    "      prefix %s; resumed from there == fresh %s\n",
                    (long long)p, P3.size(), (long long)rows, rows_cover ? "yes" : "NO",
                    i_ok ? "yes (bitwise)" : "NO");
    }

    // ---- x: contract violations ----------------------------------------------------------
    {
        m.reset(0);
        auto s = make(m, 0, greedy, 61);
        Sampler f(greedy, 1);
        s->start(p1, f);   // pos |p1|, MTP rows |p1|-1
        bool t1 = false, t2 = false, t3 = false;
        try {   // claims more than the slot holds
            make(m, 0, greedy, 62)->start(P2, f, p1.size() + 1);
        } catch (const std::logic_error&) {
            t1 = true;
        }
        if (m.has_mtp()) {
            m.mtp_truncate(0, int64_t(p1.size()) - 3);   // rows no longer cover the prefix
            try {
                make(m, 0, greedy, 63)->start(P2, f, p1.size());
            } catch (const std::logic_error&) {
                t2 = true;
            }
        } else {
            t2 = true;
        }
        try {   // regenerate without logits
            make(m, 0, greedy, 64)->start(p1, f, p1.size());
        } catch (const std::invalid_argument&) {
            t3 = true;
        }
        all = all && t1 && t2 && t3;
        std::printf("    auto resume contract: position mismatch %s, MTP rows short %s, regenerate w/o logits %s\n",
                    t1 ? "throws" : "NOT REJECTED", t2 ? "throws" : "NOT REJECTED", t3 ? "throws" : "NOT REJECTED");
    }
    m.reset(0);
    m.reset(1);
    return all;
}

}  // namespace nemo
