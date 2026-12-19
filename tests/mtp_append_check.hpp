// Regression guard for lever 2 (cache-only MTP rows, REPORT-mtp-skip.md), shared by
// tests/test_orchestrator.cpp (CPU) and tests/test_metal_equiv.cpp (Metal).
//
// MtpSession::start now (1) asks no prefill chunk for all-row logits and (2) builds the
// prompt's MTP rows with NemoModel::mtp_append (no MTP FFN/MoE, no readout); commit_draft
// uses mtp_append too. This replays the OLD algorithm on slot 1 -- all-row logits per
// chunk, then one full mtp_step per prompt row -- and requires, bitwise: same first
// token, same last-token logits, same last hidden, same main caches (KV, indexer, GDP)
// and same MTP KV + indexer rows. Everything a later draft/verify reads is then equal,
// so every MTP transcript is unchanged. Then the commit_draft shape: one mtp_append of
// several rows == the same rows via per-row mtp_step.
// Leaves slots 0 and 1 reset.
#pragma once

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#include "core/kvcache.hpp"
#include "core/model.hpp"
#include "core/sampler.hpp"

namespace nemo {

inline bool mtp_rows_equal(const NemoModel& m, int a, int b, int64_t len) {
    const KVView x = m.mtp_kv().view(0, a, {0, len}), y = m.mtp_kv().view(0, b, {0, len});
    if (std::memcmp(x.k, y.k, size_t(len) * x.row_bytes) || std::memcmp(x.v, y.v, size_t(len) * x.row_bytes)) return false;
    const IndexerCache& ic = m.mtp_indexer();
    for (int l = 0; l < ic.n_layers(); ++l) {
        const IndexerView p = ic.view(l, a, {0, len}), q = ic.view(l, b, {0, len});
        if (std::memcmp(p.key, q.key, size_t(len) * p.key_row_bytes) || std::memcmp(p.scale, q.scale, size_t(len) * size_t(p.k_heads) * 4)) return false;
    }
    return true;
}

inline bool main_caches_equal(const NemoModel& m, int a, int b, int64_t len) {
    const KVCache& kv = m.kv();
    for (int l = 0; l < kv.n_layers(); ++l) {
        const KVView x = kv.view(l, a, {0, len}), y = kv.view(l, b, {0, len});
        if (std::memcmp(x.k, y.k, size_t(len) * x.row_bytes) || std::memcmp(x.v, y.v, size_t(len) * x.row_bytes)) return false;
    }
    const IndexerCache& ic = m.indexer();
    for (int l = 0; l < ic.n_layers(); ++l) {
        const IndexerView x = ic.view(l, a, {0, len}), y = ic.view(l, b, {0, len});
        if (std::memcmp(x.key, y.key, size_t(len) * x.key_row_bytes) || std::memcmp(x.scale, y.scale, size_t(len) * size_t(x.k_heads) * 4)) return false;
    }
    const GdpStateStore& g = m.gdp_state();
    for (int l = 0; l < g.n_layers(); ++l)
        if (std::memcmp(g.block(a, l), g.block(b, l), g.shape().layer_bytes())) return false;
    return true;
}

inline bool mtp_append_matches_mtp_step(NemoModel& m, const std::vector<int32_t>& prompt, const SamplerParams& sp) {
    const int V = m.vocab(), D = m.params().dim;
    const int64_t n = int64_t(prompt.size());
    // new: MtpSession::start on slot 0
    MtpSession sess(m, 0, sp, 1234);
    Sampler f_new(sp, 3);
    const std::vector<int32_t> seq = sess.start(prompt, f_new);
    const std::vector<float> lg_new = m.last_logits();
    // old: all-row logits per chunk + one full mtp_step per prompt row, on slot 1
    m.reset(1);
    std::vector<float> hid, lg, all_h;
    for (const TokenRange& r : chunk_ranges(0, n, m.config().prefill_chunk)) {
        m.forward(prompt.data() + r.begin, int(r.n()), 1, &lg, &hid);
        all_h.insert(all_h.end(), hid.begin(), hid.end());
    }
    const std::vector<float> lg_old(lg.end() - V, lg.end());
    Sampler f_old(sp, 3);
    const int32_t first_old = f_old.sample(lg_old.data(), V);
    std::vector<float> ml(size_t(V), 0.f), mh(size_t(D), 0.f);
    for (int64_t p = 1; p < n; ++p) m.mtp_step(1, all_h.data() + size_t(p - 1) * size_t(D), prompt[size_t(p)], ml.data(), mh.data());
    const bool first_eq = seq.back() == first_old, logits_eq = lg_new == lg_old,
               hidden_eq = m.last_hidden(0) == m.last_hidden(1),
               main_eq = m.pos(0) == n && m.pos(1) == n && main_caches_equal(m, 0, 1, n),
               rows_eq = m.mtp_len(0) == n - 1 && m.mtp_len(1) == n - 1 && mtp_rows_equal(m, 0, 1, n - 1);
    // commit_draft shape: truncate, then k rows in ONE mtp_append vs k per-row mtp_step
    const int64_t keep = 2;
    const int k = int(std::min<int64_t>(5, n - 1 - keep));
    m.mtp_truncate(0, keep);
    m.mtp_truncate(1, keep);
    m.mtp_append(0, all_h.data() + size_t(keep) * size_t(D), prompt.data() + keep + 1, k);
    for (int i = 0; i < k; ++i)
        m.mtp_step(1, all_h.data() + size_t(keep + i) * size_t(D), prompt[size_t(keep + 1 + i)], ml.data(), mh.data());
    const bool commit_eq = k > 0 && m.mtp_len(0) == keep + k && m.mtp_len(1) == keep + k && mtp_rows_equal(m, 0, 1, keep + k);
    m.reset(0);
    m.reset(1);
    std::printf("    cache-only MTP rows (%lld-token prompt, chunk %d): first token %s, last logits %s, last hidden %s,\n"
                "      main caches %s, %lld MTP KV+indexer rows %s old per-row mtp_step; commit shape (%d rows, one call) %s\n",
                (long long)n, m.config().prefill_chunk, first_eq ? "==" : "!=", logits_eq ? "bitwise ==" : "DIFFER",
                hidden_eq ? "bitwise ==" : "DIFFERS", main_eq ? "bitwise ==" : "DIFFER", (long long)(n - 1),
                rows_eq ? "bitwise ==" : "DIFFER from", k, commit_eq ? "bitwise ==" : "DIFFERS");
    return first_eq && logits_eq && hidden_eq && main_eq && rows_eq && commit_eq;
}

// perf-prefetch-mtp round: the same guard with EngineConfig::mtp_append_kv_only (only the
// cache-row ops + one strided op per input-norm half), then the setting restored. Rows,
// logits, hiddens and main caches must again be bitwise the old per-row mtp_step result.
inline bool mtp_append_kv_only_matches(NemoModel& m, const std::vector<int32_t>& prompt, const SamplerParams& sp) {
    const bool was = m.config().mtp_append_kv_only;
    m.set_mtp_append_kv_only(true);
    bool ok = false;
    try {
        std::printf("    [mtp_append kv-only]\n");
        ok = mtp_append_matches_mtp_step(m, prompt, sp);
    } catch (...) {
        m.set_mtp_append_kv_only(was);
        throw;
    }
    m.set_mtp_append_kv_only(was);
    return ok;
}

}  // namespace nemo
