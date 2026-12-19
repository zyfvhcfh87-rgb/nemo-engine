// Prefix checkpoints under --spec auto (perf2-ckpt-auto, docs/reports/REPORT-perf2-ckpt-auto.md),
// shared by tests/test_orchestrator.cpp (CPU) and tests/test_metal_equiv.cpp (Metal).
//
// Serve's Generator path k under auto: restore the deepest checkpoint inside the common prefix
// that an auto prefill saved (its MTP rows cover it), then AutoSession::start resumes there with
// the next prompt's own checkpoint plan. Every resume is compared with a fresh UNPLANNED
// AutoSession::start of the same prompt on slot 1, BITWISE: first logits, KV / indexer / GDP,
// MTP rows, last hidden, the decode transcript and the settled end state. Cases:
//   p   a planned cold prefill (hint splits, saves right after each forward's MTP rows) ==
//       the unplanned one; every record is an auto resume point (MTP rows >= P - 1);
//   k   after a drafted decode (verify / rollback on the scratch bank, a prefix-bank snapshot,
//       deferred MTP rows dropped), a prompt diverging inside the cached one: restore + planned
//       resume == fresh -- greedy, and sampled for two seeds (per-seed equal, seeds differ);
//   kk  a second, earlier divergence from the checkpoints the first resume left: they survived
//       its decode (verifies) and its own saves;
//   b   path b after path k: the prefix-bank snapshot of the resumed prompt survives checkpoint
//       saves / restores and verifies in between (no GDP store slot overlap);
//   n   negative control: truncate + MTP rows without the GDP / hidden restore != fresh;
//   r   plain-saved records (prefill_split: no MTP rows) are never auto resume points; an auto
//       save at the same position (a refresh) makes one;
//   i   an interrupt inside a planned resumed prefill (`stop`): the records saved before it stay
//       resume points; resuming from the interrupted position, and from such a record, == fresh;
//   x   a bad plan throws before the slot is touched; a regenerate takes no plan.
// The model needs n_slots >= 2, the prefix bank and prefix_checkpoints >= the records the three
// plans leave (no LRU eviction: checked). Leaves slots 0 and 1 reset.
#pragma once

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "auto_resume_check.hpp"

namespace nemo {

struct AutoCkptSpec {
    std::vector<int32_t> p1;       // first prompt: cold, planned with `hints` (+ the tail save)
    std::vector<int64_t> hints;    // p1's message boundaries
    size_t c2 = 0;                 // 2nd prompt = p1[0, c2) + t2: diverges inside p1
    std::vector<int32_t> t2;
    std::vector<int64_t> hints2;   // 2nd / 3rd prompt's message boundaries
    size_t c3 = 0;                 // 3rd prompt = p2[0, c3) + t3: diverges earlier again
    std::vector<int32_t> t3;
    std::vector<int32_t> xb;       // path b after path k: p2 + xb
};

inline bool auto_ckpt_matches_fresh(NemoModel& m, const AutoCkptSpec& sp, StopAtObserver* stop = nullptr) {
    using namespace auto_resume_detail;
    const int N = m.prefix_checkpoint_capacity();
    if (m.config().n_slots < 2 || N < 1 || !m.prefix_snapshots())
        throw std::logic_error("auto_ckpt_matches_fresh: needs 2 slots, prefix checkpoints and the prefix bank");
    const SamplerParams greedy{0.f, 1.f, 0.f}, sampled;
    const int chunk = m.config().prefill_chunk, mp = m.split_min_piece();
    const int n_dec = 12;
    auto cat = [](const std::vector<int32_t>& a, size_t n, const std::vector<int32_t>& b) {
        std::vector<int32_t> v(a.begin(), a.begin() + std::ptrdiff_t(n));
        v.insert(v.end(), b.begin(), b.end());
        return v;
    };
    auto plan_of = [&](int64_t r0, const std::vector<int32_t>& P, const std::vector<int64_t>& h) {
        return plan_checkpoint_prefill(r0, int64_t(P.size()), chunk, mp, h, 8);
    };
    auto deepest = [](const std::vector<int64_t>& v, int64_t lim) {
        int64_t b = -1;
        for (int64_t x : v)
            if (x <= lim) b = std::max(b, x);
        return b;
    };
    auto all_resumable = [&](int slot) {
        for (int i = 0; i < N; ++i)
            if (m.prefix_checkpoint_pos(slot, i) >= 0 && !m.prefix_checkpoint_resumable(slot, i)) return false;
        return true;
    };
    const std::vector<int32_t>& P1 = sp.p1;
    const std::vector<int32_t> P2 = cat(P1, sp.c2, sp.t2);
    const std::vector<int32_t> P3 = cat(P2, sp.c3, sp.t3);
    const CkptPrefillPlan pl1 = plan_of(0, P1, sp.hints);
    bool all = true;

    // ---- p: planned cold prefill == unplanned ------------------------------------------
    m.reset(0);
    m.reset(1);
    {
        auto s0 = make(m, 0, greedy, 5), s1 = make(m, 1, greedy, 5);
        Sampler f0(greedy, 6), f1(greedy, 6);
        const std::vector<int32_t> q0 = s0->start(P1, f0, 0, nullptr, &pl1);
        const std::vector<float> l0 = m.last_logits();
        const std::vector<int32_t> q1 = s1->start(P1, f1);
        const bool eq = q0 == q1 && bitwise(l0, m.last_logits()) && same_state(m, 0, 1, int64_t(P1.size()));
        const bool recs = m.prefix_checkpoint_positions(0) == pl1.saves && all_resumable(0) && m.prefix_checkpoint_positions(1).empty();
        all = all && eq && recs && !pl1.saves.empty();
        std::printf("    auto planned prefill (%zu tokens, chunk %d, min piece %d, %zu splits, saves at", P1.size(), chunk, mp,
                    pl1.splits.size());
        for (int64_t s : pl1.saves) std::printf(" %lld", (long long)s);
        std::printf("): == unplanned %s; records = saves, all auto resume points %s\n", eq ? "bitwise" : "DIFFERS", recs ? "yes" : "NO");
    }

    // previous request on slot 0: planned cold P1, the prefix-bank snapshot (Generator, serve), a
    // drafted decode (verifies overwrite the scratch bank, roll back, queue MTP rows); the
    // session's deferred rows are parked and then obsolete (path k cuts below them)
    auto previous = [&](uint64_t seed, uint64_t* drafted) {
        m.reset(0);
        auto s = make(m, 0, greedy, seed);
        Sampler f(greedy, seed + 1), pl(greedy, seed + 2);
        std::vector<int32_t> seq = s->start(P1, f, 0, nullptr, &pl1);
        m.snapshot_prefix(0);
        while (seq.size() < P1.size() + 14) s->step(seq, pl);
        if (drafted) *drafted = s->stats().drafted;
        std::vector<float> h;
        std::vector<int32_t> t;
        s->take_pending(h, t);
    };
    // path k on slot 0 for a prompt P sharing `common` ids with what the slot holds
    auto restore_k = [&](const std::vector<int32_t>& P, size_t common, int64_t* at) {
        const int64_t lim = std::min<int64_t>({int64_t(common), int64_t(P.size()) - 1, m.pos(0)});
        const int i = m.prefix_checkpoint_find(0, lim, true);
        *at = i >= 0 ? m.prefix_checkpoint_pos(0, i) : -1;
        if (i < 0) return false;
        m.prefix_checkpoint_restore(0, i);
        return m.pos(0) == *at && (!m.has_mtp() || m.mtp_len(0) >= *at - 1);
    };
    auto run_ok = [](const Run& r, const Run& f) {
        return r.start_state && r.end_state && bitwise(r.first_logits, f.first_logits) && r.seq == f.seq;
    };

    // ---- k: path k after a drafted decode, greedy ---------------------------------------
    const int64_t want2 = deepest(pl1.saves, int64_t(sp.c2));
    uint64_t drafted = 0;
    previous(11, &drafted);
    int64_t at2 = -1;
    const bool r2 = restore_k(P2, sp.c2, &at2);
    const CkptPrefillPlan pl2 = plan_of(at2, P2, sp.hints2);
    Run f2;
    const Run k2 = resume_vs_fresh(m, P2, size_t(at2), greedy, 21, n_dec, nullptr, &f2, &pl2);
    const bool k_ok = drafted > 0 && r2 && want2 > 0 && at2 == want2 && run_ok(k2, f2) && all_resumable(0);
    all = all && k_ok;
    std::printf("    auto path k (greedy): %llu drafted tokens since the save; prompt 2 = %zu ids, common %zu -> restored the\n"
                "      checkpoint at %lld (want %lld), planned resume of %zu ids: first logits + caches + MTP rows + hidden + %d-token\n"
                "      transcript + end state %s fresh\n",
                (unsigned long long)drafted, P2.size(), sp.c2, (long long)at2, (long long)want2, P2.size() - size_t(std::max<int64_t>(at2, 0)),
                n_dec, k_ok ? "bitwise ==" : "DIFFER from");

    // ---- kk: a second, earlier divergence from what the first resume left -----------------
    {
        std::vector<int64_t> recs;
        for (int64_t s : pl1.saves)
            if (s <= at2) recs.push_back(s);
        recs.insert(recs.end(), pl2.saves.begin(), pl2.saves.end());
        std::sort(recs.begin(), recs.end());
        recs.erase(std::unique(recs.begin(), recs.end()), recs.end());
        const bool fits = int(recs.size()) <= N && m.prefix_checkpoint_positions(0) == recs;
        const int64_t want3 = deepest(recs, int64_t(sp.c3));
        int64_t at3 = -1;
        const bool r3 = restore_k(P3, sp.c3, &at3);
        const CkptPrefillPlan pl3 = plan_of(at3, P3, sp.hints2);
        Run f3;
        const Run k3 = resume_vs_fresh(m, P3, size_t(at3), greedy, 31, n_dec, nullptr, &f3, &pl3);
        const bool kk_ok = fits && r3 && want3 > 0 && at3 == want3 && at3 < at2 && run_ok(k3, f3);
        all = all && kk_ok;
        std::printf("    auto path k again (prompt 3 = %zu ids, common %zu): records after resume 1 as planned %s; restored %lld "
                    "(want %lld) == fresh %s\n",
                    P3.size(), sp.c3, fits ? "yes" : "NO", (long long)at3, (long long)want3, kk_ok ? "bitwise" : "NO");
    }

    // ---- k sampled: per-seed equal through the restore; seeds differ --------------------------
    {
        bool ok = true;
        std::vector<int32_t> seqs[2];
        for (int k = 0; k < 2; ++k) {
            previous(13, nullptr);
            int64_t at = -1;
            ok = ok && restore_k(P2, sp.c2, &at) && at == want2;
            const CkptPrefillPlan pl = plan_of(at, P2, sp.hints2);
            Run f;
            const Run r = resume_vs_fresh(m, P2, size_t(at), sampled, 42 + uint64_t(k), n_dec, nullptr, &f, &pl);
            ok = ok && run_ok(r, f);
            seqs[k] = r.seq;
        }
        ok = ok && seqs[0] != seqs[1];
        all = all && ok;
        std::printf("    auto path k (sampled, seeds 42 / 43): each == fresh, seeds differ: %s\n", ok ? "yes" : "NO");
    }

    // ---- b after k: the prefix-bank snapshot survives checkpoint traffic + verifies ---------
    {
        previous(15, nullptr);
        int64_t at = -1;
        bool ok = restore_k(P2, sp.c2, &at);
        const CkptPrefillPlan pl = plan_of(at, P2, sp.hints2);
        auto s = make(m, 0, greedy, 16);
        Sampler f(greedy, 17), pls(greedy, 18);
        std::vector<int32_t> seq = s->start(P2, f, size_t(at), nullptr, &pl);
        m.snapshot_prefix(0);   // Generator: the next request's path-b point
        while (seq.size() < P2.size() + 8) s->step(seq, pls);
        const int ic = m.prefix_checkpoint_save(0);   // GDP copy live -> checkpoint slot (decode position)
        while (seq.size() < P2.size() + 14) s->step(seq, pls);
        const uint64_t drafted_b = s->stats().drafted;
        std::vector<float> h;
        std::vector<int32_t> t;
        s->take_pending(h, t);
        m.prefix_checkpoint_restore(0, ic);           // GDP copy checkpoint slot -> live
        m.truncate(0, int64_t(P2.size()));
        m.restore_prefix(0);
        if (m.has_mtp()) m.mtp_truncate(0, int64_t(P2.size()) - 1);
        Run fb;
        const Run rb = resume_vs_fresh(m, cat(P2, P2.size(), sp.xb), P2.size(), greedy, 19, n_dec, nullptr, &fb);
        ok = ok && drafted_b > 0 && run_ok(rb, fb);
        all = all && ok;
        std::printf("    auto path b after path k (%llu drafted tokens, a checkpoint save + restore in between): == fresh %s\n",
                    (unsigned long long)drafted_b, ok ? "bitwise" : "NO");
    }

    // ---- n: negative control -----------------------------------------------------------------
    {
        previous(11, nullptr);
        const int i = m.prefix_checkpoint_find(0, int64_t(sp.c2), true);
        const int64_t at = i >= 0 ? m.prefix_checkpoint_pos(0, i) : 0;
        m.truncate(0, at);   // KV / indexer only: GDP + last hidden stay those of the decode
        if (m.has_mtp()) m.mtp_truncate(0, at - 1);
        Run fn;
        const Run rn = resume_vs_fresh(m, P2, size_t(at), greedy, 21, 0, nullptr, &fn);
        const bool differs = i >= 0 && !rn.start_state && !bitwise(rn.first_logits, fn.first_logits);
        all = all && differs;
        std::printf("    negative control (truncate to %lld without the GDP / hidden restore): %s\n", (long long)at,
                    differs ? "differs from fresh (as expected)" : "DOES NOT DIFFER");
    }

    // ---- r: plain-saved records are not auto resume points --------------------------------------
    if (m.has_mtp()) {
        m.reset(0);
        m.prefill_split(P1, 0, pl1.splits, pl1.saves);   // plain prefill: no MTP rows
        const bool none = m.prefix_checkpoint_find(0, int64_t(P1.size()), true) < 0 && m.prefix_checkpoint_find(0, int64_t(P1.size())) >= 0;
        // rows that do cover the prefix, then a plain save and an auto save at the same position
        const int64_t P = m.pos(0);
        const std::vector<float> h(size_t(m.params().dim) * size_t(P - 1), 0.5f);
        m.mtp_append(0, h.data(), P1.data() + 1, int(P - 1));
        const int i = m.prefix_checkpoint_save(0);
        const bool plain_not = !m.prefix_checkpoint_resumable(0, i);
        const uint64_t saves = m.prefix_checkpoint_stats().saves;
        const int j = m.prefix_checkpoint_save(0, true);   // refresh: no copy, now vouched
        const bool refreshed = j == i && m.prefix_checkpoint_resumable(0, i) && m.prefix_checkpoint_stats().saves == saves &&
                               m.prefix_checkpoint_mtp_len(0, i) == P - 1;
        m.mtp_truncate(0, P - 3);   // rows below P - 1: no longer a resume point
        const bool cut = !m.prefix_checkpoint_resumable(0, i) && m.prefix_checkpoint_mtp_len(0, i) == P - 3;
        const bool ok = none && plain_not && refreshed && cut;
        all = all && ok;
        std::printf("    plain-saved records: auto resume points %s; auto refresh -> resume point %s; MTP rows cut -> not %s\n",
                    none && plain_not ? "none (as expected)" : "SOME", refreshed ? "yes" : "NO", cut ? "yes" : "NO");
    }

    // ---- i: interrupt inside a planned resumed prefill --------------------------------------
    if (stop) {
        previous(41, nullptr);
        int64_t at = -1;
        bool ok = restore_k(P2, sp.c2, &at);
        const CkptPrefillPlan pl = plan_of(at, P2, sp.hints2);
        int64_t s1 = -1;   // the first planned save past the restore point
        for (int64_t s : pl.saves)
            if (s > at && s1 < 0) s1 = s;
        bool threw = false;
        {
            auto s = make(m, 0, greedy, 42);
            Sampler f(greedy, 1);
            stop->slot = 0;
            stop->at = s1 + 1;   // the forward after the save at s1
            try {
                s->start(P2, f, size_t(at), nullptr, &pl);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            stop->at = -1;
        }
        const int64_t p = m.pos(0);
        const int is1 = m.prefix_checkpoint_find(0, s1, true);
        ok = ok && s1 > at && threw && p > s1 && p < int64_t(P2.size()) && (!m.has_mtp() || m.mtp_len(0) >= p - 1) && is1 >= 0 &&
             m.prefix_checkpoint_pos(0, is1) == s1;
        // resume from the interrupted position (Generator path a), then from the record at s1 (path k)
        Run fi;
        const CkptPrefillPlan pli = plan_of(p, P2, sp.hints2);
        const Run ri = resume_vs_fresh(m, P2, size_t(p), greedy, 43, n_dec, nullptr, &fi, &pli);
        int64_t at_s1 = -1;
        const bool rs = restore_k(P2, size_t(s1), &at_s1) && at_s1 == s1;
        Run fs;
        const CkptPrefillPlan pls = plan_of(s1, P2, sp.hints2);
        const Run rk = resume_vs_fresh(m, P2, size_t(s1), greedy, 44, n_dec, nullptr, &fs, &pls);
        ok = ok && run_ok(ri, fi) && rs && run_ok(rk, fs);
        all = all && ok;
        std::printf("    interrupt in the resumed prefill (restore %lld, stop after the save at %lld, pos %lld of %zu): record kept;\n"
                    "      resume from %lld == fresh, restore %lld + resume == fresh: %s\n",
                    (long long)at, (long long)s1, (long long)p, P2.size(), (long long)p, (long long)s1, ok ? "yes (bitwise)" : "NO");
    }

    // ---- x: plan contract ---------------------------------------------------------------------
    {
        m.reset(0);
        auto s = make(m, 0, greedy, 61);
        Sampler f(greedy, 1);
        s->start(P1, f);   // pos |P1|, MTP rows |P1| - 1
        const int64_t pos = m.pos(0), rows = m.mtp_len(0);
        bool t1 = false, t2 = false, t3 = false;
        CkptPrefillPlan bad;
        bad.saves = {1};   // not a forward boundary (chunk > 1)
        try {
            make(m, 0, greedy, 62)->start(P1, f, 0, nullptr, &bad);
        } catch (const std::invalid_argument&) {
            t1 = m.pos(0) == pos && m.mtp_len(0) == rows;   // checked before the reset
        }
        CkptPrefillPlan unsorted;
        unsorted.splits = {int64_t(P1.size()) - 2, 3};
        try {
            make(m, 0, greedy, 63)->start(P1, f, 0, nullptr, &unsorted);
        } catch (const std::invalid_argument&) {
            t2 = m.pos(0) == pos;
        }
        CkptPrefillPlan regen;
        regen.saves = {int64_t(P1.size())};
        const std::vector<float> lg = m.last_logits();
        try {
            make(m, 0, greedy, 64)->start(P1, f, P1.size(), lg.data(), &regen);
        } catch (const std::invalid_argument&) {
            t3 = m.pos(0) == pos;
        }
        const bool ok = chunk > 1 && t1 && t2 && t3;
        all = all && ok;
        std::printf("    plan contract: save off the forward grid %s, unsorted splits %s, regenerate with saves %s (slot untouched)\n",
                    t1 ? "throws" : "NOT REJECTED", t2 ? "throws" : "NOT REJECTED", t3 ? "throws" : "NOT REJECTED");
    }
    m.reset(0);
    m.reset(1);
    return all;
}

}  // namespace nemo
