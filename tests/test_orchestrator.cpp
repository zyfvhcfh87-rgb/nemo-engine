// Orchestrator integration tests (SYNTHETIC mini-model only; see tests/orch_synth.hpp).
// Never opens real weights, manifest, params.json or tekken.json.
//
// usage: test_orchestrator <scratch dir>     (tests/run_orchestrator.sh passes build/orch)
#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "core/chat_template.hpp"
#include "core/cpu_ops.hpp"
#include "core/image_io.hpp"
#include "core/kvcache.hpp"
#include "core/model.hpp"
#include "core/mtp.hpp"
#include "core/router.hpp"
#include "core/sampler.hpp"
#include "core/schedule.hpp"
#include "core/weights.hpp"
#include "auto_ckpt_check.hpp"
#include "auto_resume_check.hpp"
#include "mtp_append_check.hpp"
#include "orch_ref.hpp"
#include "orch_synth.hpp"
#include "tokenizer/nemo_tokenizer.hpp"
#include "vision_oracle.hpp"

using namespace nemo;
using testref::RefModel;   // the independent reference (tests/orch_ref.hpp)

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if (!(c)) { ++g_failed; std::fprintf(stderr, "    CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); } \
    } while (0)
#define CHECK_THROWS(expr)                                                               \
    do {                                                                                 \
        ++g_checks;                                                                      \
        bool thrown_ = false;                                                            \
        try { expr; } catch (const std::exception&) { thrown_ = true; }                  \
        if (!thrown_) { ++g_failed; std::fprintf(stderr, "    CHECK FAILED %s:%d: expected throw: %s\n", __FILE__, __LINE__, #expr); } \
    } while (0)

static std::string g_dir;                   // scratch root
static std::string model_dir() { return g_dir + "/model"; }
static std::string shared_dir() { return g_dir + "/model_shared"; }
static std::string mtpreal_dir() { return g_dir + "/model_mtpreal"; }
static std::string tekken_path() { return g_dir + "/tekken.json"; }

static std::vector<std::string> tensor_names(const WeightStore& ws) {
    std::vector<std::string> v;
    for (const auto& kv : ws.tensors()) v.push_back(kv.first);
    return v;
}
static int argmax(const float* x, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i) if (x[i] > x[b]) b = i;
    return b;
}
static std::vector<int32_t> make_prompt(int n, uint64_t seed, int V) {
    Rng r(seed);
    std::vector<int32_t> p;
    for (int i = 0; i < n; ++i) p.push_back(int32_t(1000 + r.next() % uint64_t(V - 1000)));
    return p;
}
static bool same_bits(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

// Greedy transcript from the reference: full recompute at every step.
struct Golden {
    std::vector<int32_t> seq;                 // prompt + generated
    std::vector<std::vector<float>> logits;   // logits that produced each generated token
};
static Golden golden_greedy(const RefModel& r, const std::vector<int32_t>& prompt, int n_new) {
    Golden g;
    g.seq = prompt;
    const int V = r.p.vocab_size;
    for (int i = 0; i < n_new; ++i) {
        const std::vector<float> lg = r.run(g.seq);
        g.logits.emplace_back(lg.end() - V, lg.end());
        g.seq.push_back(argmax(g.logits.back().data(), V));
    }
    return g;
}

static EngineConfig small_cfg() {
    EngineConfig c;
    c.n_slots = 2;
    c.capacity = 256;
    c.prefill_chunk = 8;
    c.arena_budget = 40ull * 16384;   // 40 slots for 464 synthetic experts: forces eviction
    return c;
}

// =====================================================================================
// tests
// =====================================================================================
static void test_pattern_parse() {
    const std::string pat = synth::kNanoPattern;
    CHECK(pat.size() == 72);
    const std::vector<PatternBlock> pb = parse_hybrid_layer_pattern(pat, "");
    CHECK(pb.size() == 40);
    int moe = 0, dense = 0, none = 0, gdp = 0;
    std::vector<int> dsa_ids, none_ids, dense_ids;
    for (const PatternBlock& b : pb) {
        if (b.mixer == MixerKind::Gdp) ++gdp; else dsa_ids.push_back(b.mixer_sublayer);
        if (b.ffn == 'E') ++moe;
        else if (b.ffn == '-') { ++dense; dense_ids.push_back(b.ffn_sublayer); }
        else { ++none; none_ids.push_back(b.mixer_sublayer); }
    }
    CHECK(gdp == 32 && moe == 28 && dense == 4 && none == 8);
    CHECK((dsa_ids == std::vector<int>{5, 12, 21, 30, 39, 48, 57, 64}));
    CHECK((dense_ids == std::vector<int>{1, 3, 69, 71}));
    CHECK((none_ids == std::vector<int>{4, 11, 20, 29, 38, 47, 56, 63}));
    std::printf("    pattern: 72 sublayers -> 40 blocks (32 GDP + 8 DSA); FFN: 28 MoE, 4 dense, 8 none\n");
    // fork layer_pattern.py:19-41 error cases
    CHECK_THROWS(parse_hybrid_layer_pattern("EM", ""));
    CHECK_THROWS(parse_hybrid_layer_pattern("M-E", ""));
    CHECK_THROWS(parse_hybrid_layer_pattern("MX", ""));
    CHECK_THROWS(parse_hybrid_layer_pattern(pat, "full,off,off,off,off"));   // 72 % 5 != 0
    CHECK_THROWS(parse_hybrid_layer_pattern(pat, "bogus"));
}

static void test_schedule_manifest() {
    WeightStore ws(model_dir());
    const std::vector<std::string> names = tensor_names(ws);
    const ManifestCensus c = ManifestCensus::from_names(names, 72);
    int with = 0, conv = 0, empty = 0, gate = 0;
    std::vector<int> dsa, other;
    for (const LayerCensus& L : c.layers) {
        if (L.n_tensors) ++with; else ++empty;
        if (L.conv) ++conv;
        if (L.gate) ++gate;
        if (L.wk && !L.conv) dsa.push_back(L.id);
        if (L.n_tensors && !L.conv && !L.wk) other.push_back(L.id);
    }
    // the census facts of docs/design-notes.md section 1, reproduced on the synthetic manifest
    CHECK(c.n_ids == 72 && with == 44 && empty == 28 && conv == 32 && gate == 28);
    CHECK((dsa == std::vector<int>{5, 12, 21, 30, 39, 48, 57, 64}));
    CHECK((other == std::vector<int>{1, 3, 69, 71}));
    CHECK(c.has_mtp && c.mtp_expert_layer == 72);

    const LayerSchedule s = schedule_from_manifest(c);
    CHECK(s.blocks.size() == 40);
    CHECK(s.n_gdp == 32 && s.n_dsa == 8 && s.n_moe == 28 && s.n_dense_ffn == 4 && s.n_indexer == 8);
    CHECK(s.n_with_tensors == 44 && s.n_empty == 0);   // every empty id is an 'E' sublayer
    CHECK(s.pattern == synth::kNanoPattern);           // manifest roles == hybrid_layer_pattern, char by char
    const std::vector<std::string> mm = reconcile(s, synth::kNanoPattern);
    CHECK(mm.empty());
    for (const auto& x : mm) std::printf("    mismatch: %s\n", x.c_str());
    CHECK(s.moe_tensor_ids.size() == 28 && s.moe_tensor_ids.front() == 5 && s.moe_tensor_ids.back() == 66);
    for (const Block& b : s.blocks) {
        if (b.ffn == FfnKind::Moe) CHECK(b.ffn_tensor_id == b.mixer_id && b.ffn_sublayer == b.mixer_id + 1);
        if (b.ffn == FfnKind::Dense) CHECK(b.ffn_tensor_id == b.ffn_sublayer && b.ffn_sublayer == b.mixer_id + 1);
        if (b.mixer == MixerKind::Dsa) CHECK(b.has_indexer && b.index_source == b.index && b.dsa_slot >= 0 && b.dsa_slot < 8);
    }
    std::printf("    manifest: 44/72 ids with tensors (32 GDP, 8 DSA @5,12,..,64, 4 dense-FFN @1,3,69,71), 28 empty 'E' ids\n");
    std::printf("    schedule roles: %s\n", s.pattern.c_str());

    // negative controls: the reconciler and the presence rules discriminate
    std::string bad = synth::kNanoPattern;
    bad[69] = 'E';
    const std::vector<std::string> mm2 = reconcile(s, bad);
    CHECK(!mm2.empty());
    if (!mm2.empty()) std::printf("    mutated pattern (69 '-' -> 'E') detected: %s\n", mm2[0].c_str());
    std::string swapped = synth::kNanoPattern;
    std::swap(swapped[4], swapped[5]);
    CHECK(!reconcile(s, swapped).empty());
    std::vector<std::string> extra = names;
    extra.push_back("layers.6.ffn.ffn.w1.weight");   // a second FFN for the DSA@5 block
    CHECK_THROWS(schedule_from_manifest(ManifestCensus::from_names(extra, 72)));
    std::vector<std::string> unk = names;
    unk.push_back("layers.10.mystery.weight");
    CHECK_THROWS(schedule_from_manifest(ManifestCensus::from_names(unk, 72)));
    const LayerSchedule su = schedule_from_manifest(ManifestCensus::from_names(unk, 72), "", /*allow_unknown=*/true);
    CHECK(su.roles[10] == SublayerRole::Unknown && !su.notes.empty());
}

static std::string sharing_string() {
    // per sublayer: own indexer on DSA @5,21,39,57; reuse ("shared") on @12,30,48,64
    std::string s;
    const std::string pat = synth::kNanoPattern;
    for (size_t i = 0; i < pat.size(); ++i) {
        std::string m = "off";
        if (pat[i] == '*') m = (i == 12 || i == 30 || i == 48 || i == 64) ? "shared" : "full";
        s += (i ? "," : "") + m;
    }
    return s;
}

static void test_schedule_sharing() {
    WeightStore ws(model_dir());
    const ManifestCensus c = ManifestCensus::from_names(tensor_names(ws), 72);
    const LayerSchedule s = schedule_from_manifest(c, sharing_string());
    CHECK(s.n_dsa == 8 && s.n_indexer == 4);
    std::map<int, const Block*> by_mixer;
    for (const Block& b : s.blocks) by_mixer[b.mixer_id] = &b;
    CHECK(by_mixer[5]->has_indexer && by_mixer[5]->indexer_slot == 0);
    CHECK(!by_mixer[12]->has_indexer && by_mixer[12]->index_source == by_mixer[5]->index);
    CHECK(!by_mixer[64]->has_indexer && by_mixer[64]->index_source == by_mixer[57]->index);
    CHECK(reconcile(s, synth::kNanoPattern, sharing_string()).empty());
    // "off" on a '*' also reuses (fork de-facto behaviour, REPORT-dsa section 2)
    std::string off = sharing_string();
    const size_t p12 = [&] { size_t pos = 0; for (int i = 0; i < 12; ++i) pos = off.find(',', pos) + 1; return pos; }();
    off.replace(p12, 6, "off");
    const LayerSchedule so = schedule_from_manifest(c, off);
    CHECK(!so.blocks[size_t(so.block_of[12])].has_indexer && so.blocks[size_t(so.block_of[12])].index_source >= 0);
    // the first DSA block cannot reuse anything
    std::string first = sharing_string();
    const size_t p5 = [&] { size_t pos = 0; for (int i = 0; i < 5; ++i) pos = first.find(',', pos) + 1; return pos; }();
    first.replace(p5, 4, "shared");
    CHECK_THROWS(schedule_from_manifest(c, first));
    std::printf("    sharing: 4 indexer blocks (@5,21,39,57), 4 reuse blocks read the preceding indexer's top-k\n");
}

static void test_kv_accounting() {
    WeightStore ws(model_dir());
    const LayerSchedule s = schedule_from_manifest(ManifestCensus::from_names(tensor_names(ws), 72));
    // Real model dims (README / params as the fork reads them); only the layer census comes
    // from the (synthetic, same-pattern) manifest.
    ModelParams real;
    real.dsa = ref::DsaDims{};            // HQ 16 x 256, indexer 4 x 128, group 128
    real.gdp = ref::GdpDims{};            // 24 x 128 / 64, NH 3, conv 4
    real.max_seq_len = int64_t(1) << 20;  // declared context
    const CacheDims dn = make_cache_dims(s, real, false);
    const CacheDims dx = make_cache_dims(s, real, true);
    CHECK(dn.dsa_layers == 8);
    CHECK(dn.kv_bytes_per_token() == 4096);                 // 8 DSA layers x 512 B
    CHECK(dx.kv_bytes_per_token() == 8 * 528);              // fork row: K|V codes + 4 fp32 scales
    CHECK(dx.indexer_bytes_per_token() == 8 * 132);         // 128 fp8 + fp32 scale
    // docs/design-notes.md section 1 ladder (revised for 8 DSA layers)
    struct Rung { const char* label; int64_t ctx; double kv_gb; };
    const Rung ladder[] = {{"32K", 1 << 15, 0.13}, {"128K", 1 << 17, 0.52}, {"512K", 1 << 19, 2.1}, {"1M", 1 << 20, 4.3}};
    std::printf("    %-5s %10s %9s %7s | %12s %11s %9s %9s\n", "ctx", "KV GB", "notes GB", "delta", "KV+scales GB", "indexer GB", "GDP MB", "total GB");
    for (const Rung& r : ladder) {
        const CacheBudget b = cache_budget(dn, r.ctx, 1), bx = cache_budget(dx, r.ctx, 1);
        const double gb = double(b.kv) / 1e9, delta = (gb - r.kv_gb) / r.kv_gb;
        CHECK(std::fabs(delta) < 0.035);   // the table is rounded; 128K reads 4,000 B/token (see report)
        std::printf("    %-5s %10.3f %9.2f %+6.1f%% | %12.3f %11.3f %9.1f %9.3f\n", r.label, gb, r.kv_gb, 100 * delta,
                    double(bx.kv) / 1e9, double(bx.indexer) / 1e9, double(bx.gdp) / 1e6, double(bx.total()) / 1e9);
    }
    CHECK(cache_budget(dn, real.max_seq_len, 1).kv == uint64_t(4096) << 20);  // declared ctx = top rung, 4.295 GB
    std::printf("    declared max_seq_len %lld: KV %.3f GB (8 DSA layers); 40-layer reading would be %.2f GB\n",
                (long long)real.max_seq_len, double(cache_budget(dn, real.max_seq_len, 1).kv) / 1e9,
                double(uint64_t(40) * 512 << 20) / 1e9);
    std::printf("    note: kvcache.hpp kContextLadder still holds the superseded 40-layer table (1M KV %.1f GB)\n", kContextLadder[3].kv_gb);

    // The model's own caches (mini dims) reserve what the accounting says (+ page rounding).
    const ModelParams mp = ModelParams::load(model_dir() + "/params.json");
    EngineConfig cfg = small_cfg();
    NemoModel m(ws, model_dir(), mp, cfg);
    const CacheDims md = m.cache_dims(true);
    CHECK(m.kv().n_layers() == 8 && m.indexer().n_layers() == 8 && m.gdp_state().n_layers() == 32);
    const CacheBudget mb = cache_budget(md, cfg.capacity, cfg.n_slots);
    const uint64_t slack = 2ull * 8 * 16384;
    CHECK(m.kv().reserved_bytes() >= mb.kv && m.kv().reserved_bytes() - mb.kv < slack);
    CHECK(m.indexer().reserved_bytes() >= mb.indexer && m.indexer().reserved_bytes() - mb.indexer < slack);
    CHECK(m.gdp_state().reserved_bytes() == 2 * mb.gdp);   // live slots + rollback snapshot slots
    std::printf("    mini caches: KV %llu B reserved vs %llu exact; indexer %llu vs %llu; GDP %llu (2 x %d slots)\n",
                (unsigned long long)m.kv().reserved_bytes(), (unsigned long long)mb.kv,
                (unsigned long long)m.indexer().reserved_bytes(), (unsigned long long)mb.indexer,
                (unsigned long long)m.gdp_state().reserved_bytes(), cfg.n_slots);
}

static void test_end_to_end() {
    WeightStore ws(model_dir());
    const ModelParams p = ModelParams::load(model_dir() + "/params.json");
    NemoModel m(ws, model_dir(), p, small_cfg());
    const int V = m.vocab();
    const std::vector<int32_t> prompt = make_prompt(21, 11, V);
    const std::vector<float> lg = m.prefill(prompt, 0);
    CHECK(std::all_of(lg.begin(), lg.end(), [](float x) { return std::isfinite(x); }));
    CHECK(m.pos(0) == 21 && m.pos(1) == 0);
    for (int l = 0; l < 8; ++l) CHECK(m.kv().length(l, 0) == 21 && m.indexer().length(l, 0) == 21 && m.kv().length(l, 1) == 0);
    int32_t tok = argmax(lg.data(), V);
    std::vector<int32_t> gen;
    for (int i = 0; i < 10; ++i) {
        const std::vector<float>& l2 = m.decode_step(0, tok);
        CHECK(std::all_of(l2.begin(), l2.end(), [](float x) { return std::isfinite(x); }));
        gen.push_back(tok);
        tok = argmax(l2.data(), V);
    }
    CHECK(m.pos(0) == 31 && m.kv().seq_len(0) == 31);
    double s0 = 0, s1 = 0;
    for (int l = 0; l < 32; ++l)
        for (size_t i = 0; i < size_t(p.gdp.H) * p.gdp.DK * p.gdp.DV; ++i) {
            s0 += std::fabs(m.gdp_state().S(0, l)[i]);
            s1 += std::fabs(m.gdp_state().S(1, l)[i]);
        }
    CHECK(s0 > 0 && s1 == 0);   // slot isolation
    const ArenaStats st = m.arena().stats();
    std::printf("    prompt 21 tok (chunks of 8) + 10 greedy decode steps; generated:");
    for (int32_t t : gen) std::printf(" %d", t);
    std::printf("\n    arena: %zu slots, hits %llu misses %llu, prefetch issued %llu / hit %llu, evictions %llu\n",
                m.arena().slot_count(), (unsigned long long)st.hits, (unsigned long long)st.misses,
                (unsigned long long)st.prefetch_issued, (unsigned long long)st.prefetch_hits, (unsigned long long)st.evictions);
    CHECK(m.unconsumed_tensors().empty());   // every synthetic dense tensor has a consumer
}

static void check_golden(const std::string& dir, const char* tag) {
    WeightStore ws(dir);
    const ModelParams p = ModelParams::load(dir + "/params.json");
    const LayerSchedule s = schedule_from_manifest(ManifestCensus::from_names(tensor_names(ws), 72), p.dsa_sharing);
    const RefModel r{ws, p, s};
    const int V = p.vocab_size, N = 12;
    const std::vector<int32_t> prompt = make_prompt(19, 23, V);
    const Golden g = golden_greedy(r, prompt, N);

    for (int chunk : {1, 5, 8, 64}) {
        EngineConfig cfg = small_cfg();
        cfg.prefill_chunk = chunk;
        NemoModel m(ws, dir, p, cfg);
        const std::vector<float>& l0 = m.prefill(prompt, 1);
        CHECK(same_bits(l0.data(), g.logits[0].data(), size_t(V)));
        int matched = same_bits(l0.data(), g.logits[0].data(), size_t(V)) ? 1 : 0;
        std::vector<int32_t> seq = prompt;
        seq.push_back(argmax(l0.data(), V));
        for (int i = 1; i < N; ++i) {
            const std::vector<float>& li = m.decode_step(1, seq.back());
            matched += same_bits(li.data(), g.logits[size_t(i)].data(), size_t(V)) ? 1 : 0;
            seq.push_back(argmax(li.data(), V));
        }
        CHECK(matched == N);
        CHECK(seq == g.seq);
        std::printf("    [%s] prefill chunk %2d: %d/%d steps bitwise == reference, transcript %s\n", tag, chunk, matched, N,
                    seq == g.seq ? "identical" : "DIFFERS");
    }
    std::printf("    [%s] golden:", tag);
    for (size_t i = prompt.size(); i < g.seq.size(); ++i) std::printf(" %d", g.seq[i]);
    std::printf("\n");
}

static void test_golden() { check_golden(model_dir(), "all-indexer"); }
static void test_golden_shared() { check_golden(shared_dir(), "dsa.sharing"); }

static void test_arena_pipelining() {
    WeightStore ws(model_dir());
    const ModelParams p = ModelParams::load(model_dir() + "/params.json");
    const int V = p.vocab_size;
    const std::vector<int32_t> prompt = make_prompt(17, 5, V);
    auto run = [&](EngineConfig cfg, std::vector<std::vector<float>>& logits, bool check_order) {
        cfg.record_events = true;
        NemoModel m(ws, model_dir(), p, cfg);
        const std::vector<int>& ids = m.schedule().moe_tensor_ids;
        int ordered = 0, windows = 0;
        auto check_window = [&] {
            const std::vector<ArenaEvent>& ev = m.events();
            ++windows;
            bool ok = true;
            for (size_t k = 0; k < ids.size(); ++k) {
                long first_pf = -1, first_f = -1;
                for (size_t e = 0; e < ev.size(); ++e) {
                    if (ev[e].layer != ids[k]) continue;
                    if (ev[e].kind == ArenaEvent::Prefetch && first_pf < 0) first_pf = long(e);
                    if (ev[e].kind == ArenaEvent::Fetch && first_f < 0) first_f = long(e);
                }
                if (k == 0) ok = ok && first_pf < 0 && first_f >= 0;          // nothing precedes the first MoE layer
                else ok = ok && first_pf >= 0 && first_f > first_pf;           // prefetch(N+1) strictly before fetch(N+1)
            }
            ordered += ok;
            m.clear_events();
        };
        std::vector<float> lg = m.prefill(prompt, 0);
        if (check_order) check_window();   // one window per prefill (chunk 64 > 17 tokens: one forward)
        logits.push_back(lg);
        int32_t tok = argmax(lg.data(), V);
        for (int i = 0; i < 8; ++i) {
            lg = m.decode_step(0, tok);
            if (check_order) check_window();
            logits.push_back(lg);
            tok = argmax(lg.data(), V);
        }
        m.arena().wait_idle();
        const ArenaStats st = m.arena().stats();
        return std::make_tuple(st, ordered, windows, m.arena().check_invariants(), m.arena().slot_count());
    };
    EngineConfig base = small_cfg();
    base.prefill_chunk = 64;
    std::vector<std::vector<float>> l_sync, l_async, l_nopf;
    auto [st, ordered, windows, inv, slots] = run(base, l_sync, true);
    CHECK(windows == 9 && ordered == windows);
    CHECK(st.prefetch_issued > 0 && st.prefetch_hits > 0 && st.evictions > 0 && st.exhausted == 0 && st.io_errors == 0);
    CHECK(inv.empty());
    std::printf("    sync reader, %zu slots: %d/%d forwards had prefetch(N+1) before fetch(N+1) for all 27 successor MoE layers\n",
                slots, ordered, windows);
    std::printf("      hits %llu misses %llu | prefetch issued %llu, later hit %llu (%.0f%% of issued), resident %llu, skipped %llu | evictions %llu\n",
                (unsigned long long)st.hits, (unsigned long long)st.misses, (unsigned long long)st.prefetch_issued,
                (unsigned long long)st.prefetch_hits, 100.0 * double(st.prefetch_hits) / double(std::max<uint64_t>(1, st.prefetch_issued)),
                (unsigned long long)st.prefetch_resident, (unsigned long long)st.prefetch_skipped, (unsigned long long)st.evictions);

    EngineConfig async = base;
    async.io_threads = 3;
    auto [st2, o2, w2, inv2, s2] = run(async, l_async, true);
    CHECK(o2 == w2 && inv2.empty() && st2.prefetch_hits > 0 && st2.exhausted == 0);
    bool same = l_sync.size() == l_async.size();
    for (size_t i = 0; same && i < l_sync.size(); ++i) same = same_bits(l_sync[i].data(), l_async[i].data(), size_t(V));
    CHECK(same);
    std::printf("    async reader (3 IO threads): logits bitwise == sync over 9 forwards; prefetch issued %llu, hit %llu\n",
                (unsigned long long)st2.prefetch_issued, (unsigned long long)st2.prefetch_hits);

    EngineConfig nopf = base;
    nopf.prefetch = false;
    auto [st3, o3, w3, inv3, s3] = run(nopf, l_nopf, false);
    same = l_sync.size() == l_nopf.size();
    for (size_t i = 0; same && i < l_sync.size(); ++i) same = same_bits(l_sync[i].data(), l_nopf[i].data(), size_t(V));
    CHECK(same && st3.prefetch_issued == 0 && inv3.empty());
    std::printf("    prefetch off: logits identical (prefetch is pure IO scheduling); misses %llu vs %llu with prefetch\n",
                (unsigned long long)st3.misses, (unsigned long long)st.misses);
    (void)o3; (void)w3; (void)s2; (void)s3;

    // Lever-4 IO policies are pure scheduling too: 2-layer lookahead, wider prediction,
    // unused-prefetch demotion, async reader -> same logits; ordering invariant still holds.
    EngineConfig pol = base;
    pol.io_threads = 3;
    pol.prefetch_depth = 2;
    pol.prefetch_width = 16;
    pol.demote_unused_prefetch = true;
    std::vector<std::vector<float>> l_pol, l_nodr;
    auto [st4, o4, w4, inv4, s4] = run(pol, l_pol, true);
    same = l_sync.size() == l_pol.size();
    for (size_t i = 0; same && i < l_sync.size(); ++i) same = same_bits(l_sync[i].data(), l_pol[i].data(), size_t(V));
    CHECK(same && o4 == w4 && inv4.empty() && st4.exhausted == 0 && st4.io_errors == 0 && st4.demand_issued > 0);
    EngineConfig nodr = base;
    nodr.demand_request = false;
    auto [st5, o5, w5, inv5, s5] = run(nodr, l_nodr, true);
    same = l_sync.size() == l_nodr.size();
    for (size_t i = 0; same && i < l_sync.size(); ++i) same = same_bits(l_sync[i].data(), l_nodr[i].data(), size_t(V));
    CHECK(same && o5 == w5 && inv5.empty() && st5.demand_issued == 0);
    std::printf("    depth 2 + width 16 + demote + async: logits bitwise == sync; issued %llu, hit %llu, wasted %llu, "
                "demand %llu; no demand request: identical, misses %llu vs %llu\n",
                (unsigned long long)st4.prefetch_issued, (unsigned long long)st4.prefetch_hits,
                (unsigned long long)st4.prefetch_wasted, (unsigned long long)st4.demand_issued,
                (unsigned long long)st5.misses, (unsigned long long)st.misses);
    (void)s4; (void)s5;

    // Replacement policy is pure IO scheduling too (REPORT-perf-arena-slru.md): SLRU (sync reader,
    // and async + demote + depth 2) -> bitwise the LRU logits; invariants hold; the default is LRU.
    CHECK(EngineConfig{}.arena_policy == ArenaPolicy::Lru);
    for (double prot : {0.25, 0.67}) {
        EngineConfig sl = base;
        sl.arena_policy = ArenaPolicy::Slru;
        sl.arena_slru_protected = prot;
        std::vector<std::vector<float>> l_sl, l_sl2;
        auto [st6, o6, w6, inv6, s6] = run(sl, l_sl, true);
        same = l_sync.size() == l_sl.size();
        for (size_t i = 0; same && i < l_sync.size(); ++i) same = same_bits(l_sync[i].data(), l_sl[i].data(), size_t(V));
        CHECK(same && o6 == w6 && inv6.empty() && st6.exhausted == 0 && st6.io_errors == 0 && st6.evictions > 0);
        EngineConfig sl2 = pol;
        sl2.arena_policy = ArenaPolicy::Slru;
        sl2.arena_slru_protected = prot;
        auto [st7, o7, w7, inv7, s7] = run(sl2, l_sl2, true);
        bool same2 = l_sync.size() == l_sl2.size();
        for (size_t i = 0; same2 && i < l_sync.size(); ++i) same2 = same_bits(l_sync[i].data(), l_sl2[i].data(), size_t(V));
        CHECK(same2 && o7 == w7 && inv7.empty() && st7.exhausted == 0 && st7.io_errors == 0);
        std::printf("    slru %.2f: logits bitwise == lru (sync and async+depth2+width16+demote); misses %llu vs lru %llu, "
                    "promotions %llu, demotions %llu\n",
                    prot, (unsigned long long)st6.misses, (unsigned long long)st.misses,
                    (unsigned long long)st6.seg_promotions, (unsigned long long)st6.seg_demotions);
        (void)s6; (void)s7;
    }
    // 240 slots (< 464 experts): reuse across forwards, so SLRU promotes / demotes / evicts its
    // own way -- logits still bitwise the same as LRU at the same budget.
    {
        EngineConfig lb = base;
        lb.arena_budget = 240ull * 16384;
        EngineConfig sb = lb;
        sb.arena_policy = ArenaPolicy::Slru;
        sb.arena_slru_protected = 0.5;
        std::vector<std::vector<float>> l_lb, l_sb;
        auto [st8, o8, w8, inv8, s8] = run(lb, l_lb, false);
        auto [st9, o9, w9, inv9, s9] = run(sb, l_sb, false);
        same = l_sync.size() == l_lb.size() && l_lb.size() == l_sb.size();
        for (size_t i = 0; same && i < l_sync.size(); ++i)
            same = same_bits(l_sync[i].data(), l_lb[i].data(), size_t(V)) && same_bits(l_lb[i].data(), l_sb[i].data(), size_t(V));
        CHECK(same && inv8.empty() && inv9.empty() && st9.seg_promotions > 0 && st9.evictions > 0 && st9.exhausted == 0);
        std::printf("    240 slots: lru misses %llu / evictions %llu; slru 0.5 misses %llu / evictions %llu, promotions %llu, "
                    "demotions %llu; logits bitwise identical\n",
                    (unsigned long long)st8.misses, (unsigned long long)st8.evictions, (unsigned long long)st9.misses,
                    (unsigned long long)st9.evictions, (unsigned long long)st9.seg_promotions,
                    (unsigned long long)st9.seg_demotions);
        (void)o8; (void)w8; (void)s8; (void)o9; (void)w9; (void)s9;
    }
}

// ---- perf-prefetch-mtp round: selective prefill lookahead + first-MoE cross-chunk prefetch ----
//   (a) router::vote_select: threshold, top-B with deterministic tie-break, union identity;
//   (b) every setting (vote 2 / 3, top-B, first-MoE, all + demote + async reader) gives logits
//       bitwise == the plain-union run over a chunked prefill + decode (IO scheduling only);
//       arena invariants hold, nothing exhausted, no IO error;
//   (c) the candidates (votes) are the same in every run (they come from bitwise-equal router
//       logits) and equal the plain union; the selection is the replayable subset: n_pred ==
//       the vote histogram's tail >= threshold (capped at top-B) for prefill-sized forwards,
//       == the union for small ones (the 8-token tail chunk, decode);
//   (d) first-MoE: one Prefetch of the first MoE layer per prefill-sized forward after the
//       first, each before that layer's Fetch; its prediction == the previous chunk's routed union.
struct WaveLog final : ForwardObserver {
    std::vector<MoeWaveInfo> w;
    void moe_wave(const MoeWaveInfo& i) override { w.push_back(i); }
};
static void test_prefetch_select() {
    {
        using router::vote_select;
        const std::vector<uint32_t> v = {0, 3, 1, 3, 2, 0, 5, 1};
        CHECK((vote_select(v, 0, 0) == std::vector<int>{1, 2, 3, 4, 6, 7}));     // union
        CHECK(vote_select(v, 1, 0) == vote_select(v, 0, 0));
        CHECK((vote_select(v, 2, 0) == std::vector<int>{1, 3, 4, 6}));
        CHECK((vote_select(v, 3, 0) == std::vector<int>{1, 3, 6}));
        CHECK((vote_select(v, 0, 2) == std::vector<int>{1, 6}));                 // 5, then 3 vs 3 -> lower id
        CHECK((vote_select(v, 0, 3) == std::vector<int>{1, 3, 6}));
        CHECK((vote_select(v, 2, 10) == std::vector<int>{1, 3, 4, 6}));          // cap above the count: no-op
        CHECK(vote_select(v, 6, 0).empty() && vote_select({}, 0, 4).empty());
    }
    WeightStore ws(model_dir());
    const ModelParams p = ModelParams::load(model_dir() + "/params.json");
    const int V = p.vocab_size;
    const std::vector<int32_t> prompt = make_prompt(40, 5, V);   // chunk 16: forwards of 16, 16, 8 tokens
    struct Run {
        std::vector<std::vector<float>> logits;
        ArenaStats st;
        std::string inv;
        std::vector<ArenaEvent> ev;
        std::vector<MoeWaveInfo> waves;
        std::vector<int> ids;
    };
    auto run = [&](EngineConfig cfg) {
        WaveLog obs;
        cfg.record_events = true;
        cfg.observer = &obs;
        Run r;
        NemoModel m(ws, model_dir(), p, cfg);
        r.ids = m.schedule().moe_tensor_ids;
        std::vector<float> lg = m.prefill(prompt, 0);
        r.logits.push_back(lg);
        for (int i = 0; i < 6; ++i) {
            lg = m.decode_step(0, argmax(lg.data(), V));
            r.logits.push_back(lg);
        }
        m.arena().wait_idle();
        r.st = m.arena().stats();
        r.inv = m.arena().check_invariants();
        r.ev = m.events();
        r.waves = obs.w;
        return r;
    };
    auto same_logits = [&](const Run& a, const Run& b) {
        bool ok = a.logits.size() == b.logits.size();
        for (size_t i = 0; ok && i < a.logits.size(); ++i) ok = same_bits(a.logits[i].data(), b.logits[i].data(), size_t(V));
        return ok;
    };
    EngineConfig base = small_cfg();
    base.prefill_chunk = 16;
    const Run u = run(base);   // plain union (the old behaviour)
    const size_t L = u.ids.size();
    CHECK(u.inv.empty() && u.waves.size() == 9 * L);   // 3 prefill forwards + 6 decode steps
    // the union run: every successor layer's prediction is its candidate set
    bool union_ok = true;
    for (const MoeWaveInfo& w : u.waves) union_ok = union_ok && w.n_pred == w.n_cand && w.n_pred_hit == w.n_cand_hit;
    CHECK(union_ok);
    EngineConfig narrow = base;
    narrow.prefetch_width = 1;
    const Run nr = run(narrow);
    CHECK(nr.inv.empty() && same_logits(u, nr) && nr.waves.size() == u.waves.size());
    bool reduced = false;
    for (size_t i = 0; i < std::min(nr.waves.size(), u.waves.size()); ++i) {
        const MoeWaveInfo& w = u.waves[i];
        CHECK(nr.waves[i].n_pred == (w.n == 1 ? std::min(1, w.n_pred) : w.n_pred));
        reduced |= nr.waves[i].n_pred < w.n_pred;
    }
    CHECK(reduced);

    struct Variant { const char* name; int vote, top_b, min_n; bool first, demote; int io; };
    const Variant vs[] = {
        {"vote 2", 2, 0, 16, false, false, 0},
        {"vote 3 + top-B 8", 3, 8, 16, false, false, 0},
        {"top-B 4", 0, 4, 16, false, false, 0},
        {"first-MoE (union)", 0, 0, 16, true, false, 0},
        {"vote 2 + top-B 12 + first-MoE + demote + async", 2, 12, 8, true, true, 3},
    };
    for (const Variant& vt : vs) {
        EngineConfig c = base;
        c.prefetch_vote = vt.vote;
        c.prefetch_top_b = vt.top_b;
        c.prefetch_vote_min_n = vt.min_n;
        c.prefetch_first_moe = vt.first;
        c.demote_unused_prefetch = vt.demote;
        c.io_threads = vt.io;
        const Run r = run(c);
        const bool logits_eq = same_logits(u, r);
        const bool arena_ok = r.inv.empty() && r.st.exhausted == 0 && r.st.io_errors == 0 && r.waves.size() == u.waves.size();
        CHECK(logits_eq && arena_ok);
        // (c) candidates == the union run's predictions; selection == the histogram replay
        bool cand_eq = true, replay_ok = true, hist_ok = true;
        long pred_sum = 0, cand_sum = 0, hit_sum = 0, cand_hit_sum = 0;
        for (size_t i = 0; arena_ok && i < r.waves.size(); ++i) {
            const MoeWaveInfo &w = r.waves[i], &w0 = u.waves[i];
            const size_t f = i / L, k = i % L;
            const bool first_layer = k == 0;
            int all = 0, hit = 0, tail = 0, tail_hit = 0;
            const int thr = std::max(1, vt.vote);
            for (int b = 0; b < MoeWaveInfo::kVoteBuckets; ++b) {
                all += w.vote_all[size_t(b)];
                hit += w.vote_hit[size_t(b)];
                if (b + 1 >= thr) {
                    tail += w.vote_all[size_t(b)];
                    tail_hit += w.vote_hit[size_t(b)];
                }
            }
            hist_ok = hist_ok && all == w.n_cand && hit == w.n_cand_hit && w.n_cand_hit <= w.n_union &&
                      w.n_pred <= w.n_cand && w.n_pred_hit <= w.n_cand_hit;
            if (!first_layer) cand_eq = cand_eq && w.n_cand == w0.n_cand && w.n_cand_hit == w0.n_cand_hit;
            const bool filtered = w.n >= vt.min_n && (vt.vote > 1 || vt.top_b > 0);
            if (!first_layer) {
                if (!filtered) replay_ok = replay_ok && w.n_pred == w.n_cand && w.n_pred_hit == w.n_cand_hit;
                else if (vt.top_b == 0) replay_ok = replay_ok && w.n_pred == tail && w.n_pred_hit == tail_hit;
                else replay_ok = replay_ok && w.n_pred == std::min(vt.top_b, tail);
            } else if (vt.first && w.n >= vt.min_n && f > 0 && u.waves[(f - 1) * L].n >= vt.min_n) {
                // (d) the previous prefill-sized chunk's routed union is the candidate set
                replay_ok = replay_ok && w.n_cand == u.waves[(f - 1) * L].n_union &&
                            (vt.vote > 1 || vt.top_b > 0 || w.n_pred == w.n_cand);
            } else {
                replay_ok = replay_ok && w.n_pred == 0 && w.n_cand == 0;   // no prediction for the first layer
            }
            if (w.n >= 8) {
                pred_sum += w.n_pred;
                cand_sum += w.n_cand;
                hit_sum += w.n_pred_hit;
                cand_hit_sum += w.n_cand_hit;
            }
        }
        CHECK(cand_eq && replay_ok && hist_ok);
        // (d) first-MoE prefetch events: count + each before a Fetch of that layer
        const int l0 = r.ids.front();
        int pf0 = 0;
        bool before = true;
        for (size_t e = 0; e < r.ev.size(); ++e) {
            if (r.ev[e].layer != l0 || r.ev[e].kind != ArenaEvent::Prefetch) continue;
            ++pf0;
            bool fetched = false;
            for (size_t j = e + 1; j < r.ev.size() && !fetched; ++j)
                fetched = r.ev[j].layer == l0 && r.ev[j].kind == ArenaEvent::Fetch;
            before = before && fetched;
        }
        const int want_pf0 = vt.first ? (vt.min_n <= 8 ? 2 : 1) : 0;   // forwards 16,16,8: all but the first qualify
        CHECK(pf0 == want_pf0 && before);
        std::printf("    %-46s logits bitwise == union: %s; prefill lookahead kept %ld of %ld candidates "
                    "(recall %ld/%ld routed); issued %llu vs %llu, hit %llu vs %llu, misses %llu vs %llu; first-MoE prefetches %d\n",
                    vt.name, logits_eq ? "yes" : "NO", pred_sum, cand_sum, hit_sum, cand_hit_sum,
                    (unsigned long long)r.st.prefetch_issued, (unsigned long long)u.st.prefetch_issued,
                    (unsigned long long)r.st.prefetch_hits, (unsigned long long)u.st.prefetch_hits,
                    (unsigned long long)r.st.misses, (unsigned long long)u.st.misses, pf0);
    }
}

// ---- perf2-prefetch-budget: vote-ordered read budget (EngineConfig::prefetch_budget) ----
//   (a) router::vote_select_ranked: vote-descending, ties -> lower id, same set as vote_select;
//   (b) budget 0 (explicit) == the old run event for event: arena events, stats, prefetch calls
//       (ascending ids) identical to the default config;
//   (c) budget > 0 (alone, + vote, + top-B, + first-MoE, + depth 2, + demote + async reader):
//       logits bitwise == the union run; every prefill-sized call passes the vote selection
//       vote-descending (ties lower id); reads per (forward, layer) <= B (depth 2: both
//       lookaheads share it); a call drops targets only once its budget is spent; small forwards
//       (tail chunk < min_n, decode) keep the old ascending unbudgeted call; arena invariants.
static void test_prefetch_budget() {
    {
        using router::vote_select;
        using router::vote_select_ranked;
        const std::vector<uint32_t> v = {0, 3, 1, 3, 2, 0, 5, 1};
        CHECK((vote_select_ranked(v, 0, 0) == std::vector<int>{6, 1, 3, 4, 2, 7}));
        CHECK((vote_select_ranked(v, 2, 0) == std::vector<int>{6, 1, 3, 4}));
        CHECK((vote_select_ranked(v, 0, 2) == std::vector<int>{6, 1}));
        CHECK((vote_select_ranked(v, 3, 0) == std::vector<int>{6, 1, 3}));
        CHECK(vote_select_ranked(v, 6, 0).empty() && vote_select_ranked({}, 0, 4).empty());
        for (int mv : {0, 1, 2, 3})
            for (int tb : {0, 1, 2, 3, 10}) {
                std::vector<int> r = vote_select_ranked(v, mv, tb);
                std::sort(r.begin(), r.end());
                CHECK(r == vote_select(v, mv, tb));
            }
    }
    WeightStore ws(model_dir());
    const ModelParams p = ModelParams::load(model_dir() + "/params.json");
    const int V = p.vocab_size;
    const std::vector<int32_t> prompt = make_prompt(40, 5, V);   // chunk 16: forwards of 16, 16, 8 tokens
    struct Run {
        std::vector<std::vector<float>> logits;
        ArenaStats st;
        std::string inv;
        std::vector<ArenaEvent> ev;
        std::vector<PrefetchCall> calls;
    };
    auto run = [&](EngineConfig cfg) {
        cfg.record_events = true;
        cfg.record_prefetch_calls = true;
        Run r;
        NemoModel m(ws, model_dir(), p, cfg);
        std::vector<float> lg = m.prefill(prompt, 0);
        r.logits.push_back(lg);
        for (int i = 0; i < 6; ++i) {
            lg = m.decode_step(0, argmax(lg.data(), V));
            r.logits.push_back(lg);
        }
        m.arena().wait_idle();
        r.st = m.arena().stats();
        r.inv = m.arena().check_invariants();
        r.ev = m.events();
        r.calls = m.prefetch_calls();
        return r;
    };
    auto same_logits = [&](const Run& a, const Run& b) {
        bool ok = a.logits.size() == b.logits.size();
        for (size_t i = 0; ok && i < a.logits.size(); ++i) ok = same_bits(a.logits[i].data(), b.logits[i].data(), size_t(V));
        return ok;
    };
    auto same_events = [](const Run& a, const Run& b) {
        bool ok = a.ev.size() == b.ev.size();
        for (size_t i = 0; ok && i < a.ev.size(); ++i)
            ok = a.ev[i].kind == b.ev[i].kind && a.ev[i].layer == b.ev[i].layer && a.ev[i].expert == b.ev[i].expert &&
                 a.ev[i].n == b.ev[i].n;
        return ok;
    };
    auto same_stats = [](const ArenaStats& a, const ArenaStats& b) {
        return a.hits == b.hits && a.misses == b.misses && a.prefetch_hits == b.prefetch_hits &&
               a.prefetch_issued == b.prefetch_issued && a.prefetch_resident == b.prefetch_resident &&
               a.prefetch_skipped == b.prefetch_skipped && a.evictions == b.evictions && a.bytes_read == b.bytes_read &&
               a.prefetch_wasted == b.prefetch_wasted && a.demand_issued == b.demand_issued && a.prefetch_over_budget == 0 &&
               b.prefetch_over_budget == 0;
    };
    EngineConfig base = small_cfg();
    base.prefill_chunk = 16;
    CHECK(EngineConfig{}.prefetch_budget == 0 && !EngineConfig{}.demote_unused_prefetch);   // library defaults
    const Run u = run(base);
    // (b) explicit budget 0 (also with the vote filter): the old path, event for event
    {
        EngineConfig z = base;
        z.prefetch_budget = 0;
        const Run r0 = run(z);
        bool calls_eq = r0.calls.size() == u.calls.size();
        for (size_t i = 0; calls_eq && i < u.calls.size(); ++i)
            calls_eq = !r0.calls[i].budgeted && r0.calls[i].ids == u.calls[i].ids && std::is_sorted(r0.calls[i].ids.begin(), r0.calls[i].ids.end());
        CHECK(same_logits(u, r0) && same_events(u, r0) && same_stats(u.st, r0.st) && calls_eq && !u.calls.empty());
        EngineConfig zv = base;
        zv.prefetch_vote = 2;
        EngineConfig zv0 = zv;
        zv0.prefetch_budget = 0;
        const Run a = run(zv), b = run(zv0);
        CHECK(same_logits(u, a) && same_events(a, b) && same_stats(a.st, b.st));
    }
    struct Variant { const char* name; int budget, vote, top_b, min_n, depth; bool first, demote; int io; };
    const Variant vs[] = {
        {"budget 3", 3, 0, 0, 16, 1, false, false, 0},
        {"budget 8", 8, 0, 0, 16, 1, false, false, 0},
        {"budget 512 (no cap in practice)", 512, 0, 0, 16, 1, false, false, 0},
        {"budget 4 + vote 2", 4, 2, 0, 16, 1, false, false, 0},
        {"budget 5 + top-B 6", 5, 0, 6, 16, 1, false, false, 0},
        {"budget 3 + first-MoE", 3, 0, 0, 16, 1, true, false, 0},
        {"budget 4 + depth 2", 4, 0, 0, 16, 2, false, false, 0},
        {"budget 2 + vote 2 + top-B 8 + first-MoE + demote + async, min_n 8", 2, 2, 8, 8, 2, true, true, 3},
    };
    for (const Variant& vt : vs) {
        EngineConfig c = base;
        c.prefetch_budget = vt.budget;
        c.prefetch_vote = vt.vote;
        c.prefetch_top_b = vt.top_b;
        c.prefetch_vote_min_n = vt.min_n;
        c.prefetch_depth = vt.depth;
        c.prefetch_first_moe = vt.first;
        c.demote_unused_prefetch = vt.demote;
        c.io_threads = vt.io;
        const Run r = run(c);
        const bool logits_eq = same_logits(u, r);
        const bool arena_ok = r.inv.empty() && r.st.exhausted == 0 && r.st.io_errors == 0;
        bool order_ok = true, gate_ok = true, budget_ok = true, drop_ok = true;
        std::map<std::pair<uint64_t, int>, size_t> per;   // (forward, layer) -> reads issued
        size_t n_budgeted = 0, issued = 0, dropped = 0, cand = 0;
        for (const PrefetchCall& pc : r.calls) {
            const bool want = pc.n >= vt.min_n;
            gate_ok = gate_ok && pc.budgeted == want && pc.votes.size() == pc.ids.size();
            if (!pc.budgeted) {
                order_ok = order_ok && std::is_sorted(pc.ids.begin(), pc.ids.end()) && pc.kept == pc.ids;
                continue;
            }
            ++n_budgeted;
            for (size_t i = 0; i + 1 < pc.ids.size(); ++i)   // votes descending, ties -> lower id
                order_ok = order_ok && (pc.votes[i] > pc.votes[i + 1] || (pc.votes[i] == pc.votes[i + 1] && pc.ids[i] < pc.ids[i + 1]));
            // the vote selection as a set
            const bool filt = pc.n >= vt.min_n && (vt.vote > 1 || vt.top_b > 0);
            for (uint32_t v : pc.votes) order_ok = order_ok && v >= uint32_t(filt ? std::max(1, vt.vote) : 1);
            if (filt && vt.top_b > 0) order_ok = order_ok && pc.ids.size() <= size_t(vt.top_b);
            // kept: an in-order subsequence of ids; drops only once the budget is spent
            size_t j = 0;
            for (size_t i = 0; i < pc.ids.size() && j < pc.kept.size(); ++i)
                if (pc.ids[i] == pc.kept[j]) ++j;
            drop_ok = drop_ok && j == pc.kept.size() && pc.issued <= pc.budget_left &&
                      (pc.kept.size() == pc.ids.size() || pc.issued == pc.budget_left);
            size_t& used = per[{pc.fwd, pc.layer}];
            budget_ok = budget_ok && pc.budget_left == size_t(vt.budget) - used;
            used += pc.issued;
            budget_ok = budget_ok && used <= size_t(vt.budget);
            issued += pc.issued;
            dropped += pc.ids.size() - pc.kept.size();
            cand += pc.ids.size();
        }
        CHECK(n_budgeted > 0);
        // the over-budget counter sees exactly the dropped targets
        CHECK(r.st.prefetch_over_budget == dropped);
        if (vt.budget <= 3) CHECK(dropped > 0);
        if (vt.budget == 512) CHECK(dropped == 0);
        CHECK(logits_eq && arena_ok && order_ok && gate_ok && budget_ok && drop_ok);
        std::printf("    %-66s logits bitwise == union: %s; %zu budgeted calls, %zu targets, %zu reads, %zu dropped; "
                    "pf issued %llu vs %llu, misses %llu vs %llu\n",
                    vt.name, logits_eq ? "yes" : "NO", n_budgeted, cand, issued, dropped,
                    (unsigned long long)r.st.prefetch_issued, (unsigned long long)u.st.prefetch_issued,
                    (unsigned long long)r.st.misses, (unsigned long long)u.st.misses);
    }
}

// Arena memory-budget clamp rule (docs/research/residency-set-spike.md §6).
static void test_arena_budget_clamp() {
    const uint64_t GiB = 1ull << 30;
    bool clamped = true;
    CHECK(clamp_arena_budget(24 * GiB, 46 * GiB, 1 * GiB, true, &clamped) == 24 * GiB && !clamped);
    clamped = false;
    CHECK(clamp_arena_budget(24 * GiB, 20 * GiB, 2 * GiB, true, &clamped) == 12 * GiB && clamped);
    clamped = false;
    CHECK(clamp_arena_budget(24 * GiB, 10 * GiB, 2 * GiB, true, &clamped) == 8 * GiB && clamped);   // floor
    clamped = true;
    CHECK(clamp_arena_budget(64ull << 20, 4 * GiB, 2 * GiB, true, &clamped) == (64ull << 20) && !clamped);  // never raises
    clamped = true;
    CHECK(clamp_arena_budget(24 * GiB, 0, 0, false, &clamped) == 24 * GiB && !clamped);  // unsampled unchanged
    std::printf("    budget clamp: 24 GiB @avail 46 -> 24; @avail 20 planned 2 -> 12; @avail 10 -> 8 floor; "
                "small request never raised; unsampled unchanged\n");
}

// Warm-start arena: cold pass saves the snapshot; restored pass runs the same forwards with
// bitwise-identical logits, zero misses / zero prefetch issued; corrupt/missing snapshot falls
// back cold with identical logits.
static void test_arena_warmstart() {
    WeightStore ws(model_dir());
    const ModelParams p = ModelParams::load(model_dir() + "/params.json");
    const int V = p.vocab_size;
    const std::vector<int32_t> prompt = make_prompt(17, 5, V);
    const std::string snap = g_dir + "/arena-warmstart-test.bin";
    const std::string corrupt = snap + ".corrupt";
    const std::string missing2 = snap + ".missing";
    std::remove(snap.c_str());
    std::remove(corrupt.c_str());
    std::remove(missing2.c_str());

    EngineConfig cfg = small_cfg();
    cfg.prefill_chunk = 64;
    cfg.arena_budget = 2048ull * 16384;  // whole synthetic working set fits: no evictions
    cfg.arena_warmstart = true;
    cfg.arena_warmstart_file = snap;
    cfg.warm_io_threads = 2;
    cfg.record_events = true;

    struct Out {
        std::vector<std::vector<float>> logits;
        ArenaWarmInfo wi;
        ArenaStats st;
        std::string inv;
        int windows = 0;
    };
    auto run = [&](const EngineConfig& c, bool save, Out& o) {
        NemoModel m(ws, model_dir(), p, c);
        const std::vector<int>& ids = m.schedule().moe_tensor_ids;
        int ordered = 0;
        auto check_window = [&] {
            const std::vector<ArenaEvent>& ev = m.events();
            ++o.windows;
            bool ok = true;
            for (size_t k = 0; k < ids.size(); ++k) {
                long first_pf = -1, first_f = -1;
                for (size_t e = 0; e < ev.size(); ++e) {
                    if (ev[e].layer != ids[k]) continue;
                    if (ev[e].kind == ArenaEvent::Prefetch && first_pf < 0) first_pf = long(e);
                    if (ev[e].kind == ArenaEvent::Fetch && first_f < 0) first_f = long(e);
                }
                if (k == 0) ok = ok && first_pf < 0 && first_f >= 0;
                else ok = ok && first_pf >= 0 && first_f > first_pf;
            }
            ordered += ok;
            m.clear_events();
        };
        std::vector<float> lg = m.prefill(prompt, 0);
        check_window();
        o.logits.push_back(lg);
        int32_t tok = argmax(lg.data(), V);
        for (int i = 0; i < 8; ++i) {
            lg = m.decode_step(0, tok);
            check_window();
            o.logits.push_back(lg);
            tok = argmax(lg.data(), V);
        }
        m.arena().wait_idle();
        CHECK(ordered == o.windows && o.windows == 9);
        if (save) CHECK(m.save_arena_snapshot());
        o.wi = m.warm_start_info();
        o.st = m.arena().stats();
        o.inv = m.arena().check_invariants();
    };
    auto same_logits = [&](const Out& a, const Out& b) {
        bool same = a.logits.size() == b.logits.size();
        for (size_t i = 0; same && i < a.logits.size(); ++i)
            same = same_bits(a.logits[i].data(), b.logits[i].data(), size_t(V));
        return same;
    };

    Out cold, warm, bad, miss;
    run(cfg, true, cold);
    CHECK(cold.wi.enabled && cold.wi.missing && !cold.wi.ok && cold.wi.restored == 0);
    CHECK(cold.st.misses > 0 && cold.st.evictions == 0 && cold.st.io_errors == 0);
    CHECK(cold.inv.empty());
    CHECK(cold.wi.saved && cold.wi.saved_entries > 0 && cold.wi.saved_entries <= 2048);

    Out half;
    run(cfg, false, half);
    CHECK(cfg.arena_restore_pct == 50 && half.wi.ok);
    CHECK(half.wi.restored == cold.wi.saved_entries / 2 && half.wi.restored > 0);
    CHECK(half.wi.warm_failed == 0 && half.wi.warm_bytes == half.wi.expected_bytes);
    CHECK(half.st.warm_restored == half.wi.restored && half.st.io_errors == 0);
    CHECK(half.inv.empty() && same_logits(cold, half));

    EngineConfig full = cfg;
    full.arena_restore_pct = 100;
    run(full, false, warm);
    CHECK(warm.wi.enabled && warm.wi.ok && !warm.wi.missing && warm.wi.restored > 0);
    CHECK(warm.wi.restored == cold.wi.saved_entries);
    CHECK(warm.wi.warm_failed == 0 && warm.wi.warm_bytes == warm.wi.expected_bytes);
    CHECK(warm.st.warm_restored == warm.wi.restored && warm.st.warm_failed == 0);
    CHECK(warm.st.warm_bytes == warm.wi.expected_bytes);
    CHECK(warm.st.misses == 0 && warm.st.prefetch_issued == 0 && warm.st.bytes_read == 0);
    CHECK(warm.st.hits > 0 && warm.inv.empty());
    CHECK(same_logits(cold, warm));

    // Corrupt header byte -> reject + cold fallback, same logits.
    {
        std::ifstream in(snap, std::ios::binary);
        std::vector<uint8_t> b((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        CHECK(!b.empty());
        b[0] ^= 0xFF;
        std::ofstream out(corrupt, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
    }
    EngineConfig cfg_bad = cfg;
    cfg_bad.arena_warmstart_file = corrupt;
    run(cfg_bad, false, bad);
    CHECK(bad.wi.enabled && !bad.wi.ok && !bad.wi.missing && !bad.wi.error.empty());
    CHECK(bad.st.warm_restored == 0 && bad.st.misses > 0 && bad.inv.empty());
    CHECK(same_logits(cold, bad));

    // Missing snapshot file -> silent cold start, same logits.
    EngineConfig cfg_missing = cfg;
    cfg_missing.arena_warmstart_file = missing2;
    run(cfg_missing, false, miss);
    CHECK(miss.wi.enabled && miss.wi.missing && !miss.wi.ok && miss.wi.restored == 0);
    CHECK(miss.st.misses > 0 && miss.inv.empty());
    CHECK(same_logits(cold, miss));

    std::printf("    warm-start: cold misses %llu, entries saved %llu; warm restored %llu, "
                "warm_bytes %llu, misses %llu, bytes_read %llu; corrupt reject '%s'; logits bitwise equal\n",
                (unsigned long long)cold.st.misses, (unsigned long long)cold.wi.saved_entries,
                (unsigned long long)warm.wi.restored, (unsigned long long)warm.st.warm_bytes,
                (unsigned long long)warm.st.misses, (unsigned long long)warm.st.bytes_read,
                bad.wi.error.c_str());
    std::remove(snap.c_str());
    std::remove(corrupt.c_str());
}

// Oracle drafter: proposes the golden continuation (one-hot q), corrupting draft 2 on
// every third step, so both the all-accept and partial-accept rollback paths run.
struct OracleDraft : DraftProvider {
    const std::vector<int32_t>& gold;
    int V;
    int steps = 0;
    std::vector<std::vector<float>> q;
    OracleDraft(const std::vector<int32_t>& g, int v) : gold(g), V(v) {}
    void propose(const std::vector<int32_t>& seq, int max_n, DraftProposal& out) override {
        q.assign(size_t(max_n), std::vector<float>(size_t(V), 0.f));
        out.n = 0;
        for (int i = 0; i < max_n && seq.size() + size_t(i) < gold.size(); ++i) {
            int32_t t = gold[seq.size() + size_t(i)];
            if (steps % 3 == 2 && i == 1) t = (t + 1) % V;
            q[size_t(i)][size_t(t)] = 1.f;
            out.tokens[i] = t;
            out.q[i] = q[size_t(i)].data();
            out.n = i + 1;
        }
        ++steps;
    }
};

static bool caches_equal(const NemoModel& m, int a, int b, int64_t len) {
    const KVCache& kv = m.kv();
    for (int l = 0; l < kv.n_layers(); ++l) {
        const KVView x = kv.view(l, a, {0, len}), y = kv.view(l, b, {0, len});
        if (std::memcmp(x.k, y.k, size_t(len) * x.row_bytes) || std::memcmp(x.v, y.v, size_t(len) * x.row_bytes)) return false;
    }
    const IndexerCache& ic = m.indexer();
    for (int l = 0; l < ic.n_layers(); ++l) {
        const IndexerView x = ic.view(l, a, {0, len}), y = ic.view(l, b, {0, len});
        if (std::memcmp(x.key, y.key, size_t(len) * x.key_row_bytes) || std::memcmp(x.scale, y.scale, size_t(len) * 4)) return false;
    }
    const GdpStateStore& g = m.gdp_state();
    for (int l = 0; l < g.n_layers(); ++l)
        if (std::memcmp(g.block(a, l), g.block(b, l), g.shape().layer_bytes())) return false;
    return true;
}

static void test_mtp() {
    WeightStore ws(model_dir());
    const ModelParams p = ModelParams::load(model_dir() + "/params.json");
    const int V = p.vocab_size;
    const LayerSchedule s = schedule_from_manifest(ManifestCensus::from_names(tensor_names(ws), 72));
    const RefModel r{ws, p, s};
    const std::vector<int32_t> prompt = make_prompt(15, 31, V);
    const int N = 14;
    const Golden g = golden_greedy(r, prompt, N);
    NemoModel m(ws, model_dir(), p, small_cfg());
    CHECK(m.has_mtp());

    // (a) greedy MTP self-speculation == greedy target decode (== reference golden)
    {
        const SamplerParams greedy{0.f, 1.f, 0.f};
        MtpSession sess(m, 0, greedy, 7);
        Sampler first(greedy, 1);
        std::vector<int32_t> seq = sess.start(prompt, first);
        MtpDecoder dec(sess, V, 99, 3);  // one SpecSession object
        while (seq.size() < g.seq.size()) dec.step(seq);
        seq.resize(g.seq.size());
        CHECK(seq == g.seq);
        const MtpStats& st = dec.stats();
        std::printf("    greedy MTP: transcript %s golden; %llu steps, acceptance %.3f, %.2f tok/step, %llu GDP re-forwards\n",
                    seq == g.seq ? "==" : "!=", (unsigned long long)st.steps, st.acceptance_rate(), st.tokens_per_step(),
                    (unsigned long long)sess.reforwards());
    }
    // (b) oracle drafts: all-accept and partial-accept rollback both reproduce the golden
    {
        const SamplerParams greedy{0.f, 1.f, 0.f};
        MtpSession sess(m, 0, greedy, 7);
        Sampler first(greedy, 1);
        std::vector<int32_t> seq = sess.start(prompt, first);
        OracleDraft od(g.seq, V);
        MtpDecoder dec(od, static_cast<TargetVerifier&>(sess), V, 5, 3);  // oracle draft half + session target half
        while (seq.size() + 1 < g.seq.size()) dec.step(seq);   // oracle always has >= 1 draft
        const size_t ov = std::min(seq.size(), g.seq.size());   // the last bonus token may run past the golden
        CHECK(ov + 1 >= g.seq.size() && std::equal(seq.begin(), seq.begin() + long(ov), g.seq.begin()));
        const MtpStats& st = dec.stats();
        CHECK(st.all_accept_steps > 0 && st.accept_len_hist[1] > 0 && sess.reforwards() > 0);
        // caches after speculative decode == a fresh prefill of the committed sequence
        const int64_t L = m.pos(0);
        CHECK(L == int64_t(seq.size()) - 1);
        m.reset(1);
        m.prefill(std::vector<int32_t>(seq.begin(), seq.begin() + L), 1);
        CHECK(m.pos(1) == L && caches_equal(m, 0, 1, L));
        std::printf("    oracle drafts: %llu steps, k-hist [%llu %llu %llu %llu], %llu re-forwards; caches == fresh prefill of %lld tokens: %s\n",
                    (unsigned long long)st.steps, (unsigned long long)st.accept_len_hist[0], (unsigned long long)st.accept_len_hist[1],
                    (unsigned long long)st.accept_len_hist[2], (unsigned long long)st.accept_len_hist[3],
                    (unsigned long long)sess.reforwards(), (long long)L, caches_equal(m, 0, 1, L) ? "yes" : "NO");
    }
    // (c) sampling (model-card defaults T=1, top_p=1, min_p=0.005): deterministic per seed
    auto sample_run = [&](uint64_t draft_seed, uint64_t verify_seed, MtpStats* out_st) {
        const SamplerParams sp;
        MtpSession sess(m, 0, sp, draft_seed);
        Sampler first(sp, 3);
        std::vector<int32_t> seq = sess.start(prompt, first);
        MtpDecoder dec(sess, V, verify_seed, 3);
        while (seq.size() < prompt.size() + 24) dec.step(seq);
        if (out_st) *out_st = dec.stats();
        // rollback contract under sampling: caches == fresh prefill of the committed tokens
        const int64_t L = m.pos(0);
        m.reset(1);
        m.prefill(std::vector<int32_t>(seq.begin(), seq.begin() + L), 1);
        CHECK(caches_equal(m, 0, 1, L));
        return seq;
    };
    MtpStats st1, st2;
    const std::vector<int32_t> a = sample_run(41, 42, &st1), b = sample_run(41, 42, &st2), c = sample_run(41, 43, nullptr);
    CHECK(a == b);
    CHECK(st1.steps == st2.steps && st1.accepted == st2.accepted && st1.emitted == st2.emitted);
    CHECK(a != c);
    std::printf("    sampled MTP (T=1, min_p=0.005): seed (41,42) twice -> identical %zu tokens; seed (41,43) differs; acceptance %.3f\n",
                a.size(), st1.acceptance_rate());
    // (d) draft-hidden-state chaining (MtpChain): replay propose() by hand. Step 1 must read
    //     the trunk hidden h_{L-2}; step j>1 the previous MTP step's post-norm (PostNorm) or
    //     pre-norm (PreNorm) hidden. Bitwise q equality pins the chained vector exactly.
    {
        std::vector<std::vector<float>> q2(2);
        for (int ci = 0; ci < 2; ++ci) {
            const MtpChain ch = ci == 0 ? MtpChain::PostNorm : MtpChain::PreNorm;
            const SamplerParams sp;
            MtpSession sess(m, 0, sp, 1234, ch);
            Sampler first(sp, 3);
            const std::vector<int32_t> seq = sess.start(prompt, first);
            const int64_t L = int64_t(seq.size());
            DraftProposal d;
            sess.propose(seq, 3, d);
            CHECK(d.n == 3 && m.mtp_len(0) == L + 1);
            std::vector<std::vector<float>> qs;
            for (int i = 0; i < d.n; ++i) qs.emplace_back(d.q[i], d.q[i] + V);
            m.mtp_truncate(0, L - 2);
            std::vector<float> h = m.last_hidden(0), hn(static_cast<size_t>(m.params().dim)), hp(hn), lg(static_cast<size_t>(V)), q(static_cast<size_t>(V));
            int32_t tok = seq.back();
            bool same = true;
            for (int i = 0; i < d.n; ++i) {
                m.mtp_step(0, h.data(), tok, lg.data(), hn.data(), hp.data());
                sampler_probs(lg.data(), V, sp, q.data());
                same &= q == qs[size_t(i)];
                tok = d.tokens[i];
                h = ch == MtpChain::PostNorm ? hn : hp;
            }
            CHECK(same);
            q2[size_t(ci)] = qs[1];
            // the rollback contract holds under either chaining (sampled run)
            MtpDecoder dec(sess, V, 77, 3);
            std::vector<int32_t> s2 = seq;
            m.mtp_truncate(0, L - 2);   // undo the hand replay: back to the propose() precondition
            while (s2.size() < seq.size() + 16) dec.step(s2);
            const int64_t P = m.pos(0);
            m.reset(1);
            m.prefill(std::vector<int32_t>(s2.begin(), s2.begin() + P), 1);
            CHECK(caches_equal(m, 0, 1, P) && m.mtp_len(0) == P - 1);
            std::printf("    chain %s: hand-replayed drafts bitwise == propose(): %s; rollback caches == fresh prefill: %s\n",
                        ci == 0 ? "PostNorm" : "PreNorm ", same ? "yes" : "NO", caches_equal(m, 0, 1, P) ? "yes" : "NO");
        }
        CHECK(q2[0] != q2[1]);  // the choice is observable at depth 2 (test is sensitive to it)
    }
    // (e) cache-only MTP rows (mtp_append, lever 2): start()'s prompt catch-up and
    //     commit_draft no longer run the MTP FFN/MoE + readout. Pin the result bitwise to the
    //     old per-row mtp_step loop (+ all-row prefill logits) on another slot.
    {
        const SamplerParams sp;
        CHECK(mtp_append_matches_mtp_step(m, prompt, sp));
        CHECK(mtp_append_kv_only_matches(m, prompt, sp));   // perf-prefetch-mtp: cache rows only
    }
}

// ---- spec-decode round: prompt-lookup drafting + the shared verify target ------------------
//   (a) lookup_draft: longest suffix n-gram first, most recent occurrence, max_n / end-of-seq
//       caps, min_ngram, self-overlapping repeats;
//   (b) greedy LookupSession (depth 8 > kMtpDepth) == the reference golden on a repetitive
//       prompt, with drafts made and rejected (GDP-replay rollbacks); caches == fresh prefill;
//   (c) sampled LookupSession: deterministic per seed, caches == fresh prefill;
//   (d) oracle drafts up to depth 8 through the shared SpecTarget (MtpSession's target half):
//       all-accept and partial accepts at every k reproduce the golden, caches == fresh prefill.
static void test_lookup() {
    {
        int32_t o[kMaxDraft] = {};
        const std::vector<int32_t> s1 = {5, 1, 2, 3, 4, 9, 1, 2, 3};
        CHECK(lookup_draft(s1, 4, 3, 2, o) == 4 && o[0] == 4 && o[1] == 9 && o[2] == 1 && o[3] == 2);
        CHECK(lookup_draft(s1, 2, 3, 2, o) == 2 && o[0] == 4 && o[1] == 9);
        const std::vector<int32_t> s2 = {1, 2, 7, 1, 2, 8, 1, 2};       // most recent [1 2] -> 8 1 2 (end-of-seq cap)
        CHECK(lookup_draft(s2, 5, 3, 2, o) == 3 && o[0] == 8 && o[1] == 1 && o[2] == 2);
        CHECK(lookup_draft({1, 2, 3, 4}, 4, 3, 1, o) == 0);
        const std::vector<int32_t> s4 = {7, 3, 9, 3};
        CHECK(lookup_draft(s4, 4, 3, 1, o) == 2 && o[0] == 9 && o[1] == 3);
        CHECK(lookup_draft(s4, 4, 3, 2, o) == 0);                       // min_ngram 2: a single token is not enough
        const std::vector<int32_t> s5 = {1, 2, 3, 9, 5, 2, 3, 8, 1, 2, 3};
        CHECK(lookup_draft(s5, 1, 3, 2, o) == 1 && o[0] == 9);          // the 3-gram wins over the newer 2-gram
        CHECK(lookup_draft(s5, 1, 2, 2, o) == 1 && o[0] == 8);
        CHECK(lookup_draft({4, 4, 4, 4}, 8, 3, 2, o) == 1 && o[0] == 4);  // overlapping repeat
        CHECK(lookup_draft(s1, 0, 3, 2, o) == 0 && lookup_draft(s1, 99, 3, 2, o) == 5);   // [1 2 3] at 1..4 -> 4 9 1 2 3
    }
    WeightStore ws(model_dir());
    const ModelParams p = ModelParams::load(model_dir() + "/params.json");
    const int V = p.vocab_size;
    const LayerSchedule s = schedule_from_manifest(ManifestCensus::from_names(tensor_names(ws), 72));
    const RefModel r{ws, p, s};
    // A random synthetic model rarely repeats its context on its own. So the prompt embeds the
    // model's own greedy continuation: P + G(P) + P, where G(P) is the golden of P. Continuing
    // it, lookup proposes G(P) again; the model may or may not follow it (accepts + rejects).
    const int N = 24;
    const std::vector<int32_t> base = make_prompt(9, 57, V);
    const Golden g0 = golden_greedy(r, base, 12);
    std::vector<int32_t> prompt = g0.seq;
    prompt.insert(prompt.end(), base.begin(), base.end());
    const Golden g = golden_greedy(r, prompt, N);
    NemoModel m(ws, model_dir(), p, small_cfg());
    auto fresh_equal = [&](const std::vector<int32_t>& seq) {
        const int64_t L = m.pos(0);
        if (L != int64_t(seq.size()) - 1) return false;
        m.reset(1);
        m.prefill(std::vector<int32_t>(seq.begin(), seq.begin() + L), 1);
        return m.pos(1) == L && caches_equal(m, 0, 1, L);
    };
    {
        const SamplerParams greedy{0.f, 1.f, 0.f};
        LookupSession sess(m, 0, greedy, 3, 1);
        Sampler first(greedy, 1);
        std::vector<int32_t> seq = sess.start(prompt, first);
        MtpDecoder dec(sess, V, 5, kMaxDraft);
        while (seq.size() < g.seq.size()) dec.step(seq);
        const bool caches = fresh_equal(seq);
        seq.resize(g.seq.size());
        const MtpStats& st = dec.stats();
        CHECK(seq == g.seq && caches);
        CHECK(st.drafted > 0 && sess.reforwards() > 0);
        std::printf("    greedy lookup (depth %d, n-gram 3..1): transcript %s golden; %llu steps, drafted %llu, accepted %llu, "
                    "%llu empty steps, %llu rollbacks; caches == fresh prefill: %s\n",
                    kMaxDraft, seq == g.seq ? "==" : "!=", (unsigned long long)st.steps, (unsigned long long)st.drafted,
                    (unsigned long long)st.accepted, (unsigned long long)st.empty_steps, (unsigned long long)sess.reforwards(),
                    caches ? "yes" : "NO");
    }
    {
        // Default depth-2 acceptance gate (0.7) + cost gate: an MTP head whose drafts are never
        // accepted stays at depth 1 (no 2nd draft is ever paid for) and is closed by the
        // cost-normalized gain gate (cooldowns, re-probes); the transcript stays golden.
        const SamplerParams greedy{0.f, 1.f, 0.f};
        const std::vector<int32_t> rp = make_prompt(8, 123, V);
        const Golden rg = golden_greedy(r, rp, 48);
        AutoSession sess(m, 0, greedy, 11, 13, 6, 3, 1, 8, 0.01f, 0.0f);
        Sampler first(greedy, 3), plain(greedy, 4);
        std::vector<int32_t> seq = sess.start(rp, first);
        while (seq.size() < rg.seq.size()) sess.step(seq, plain);
        const bool golden = seq.size() >= rg.seq.size() && std::equal(rg.seq.begin(), rg.seq.end(), seq.begin());
        const AutoStats as = sess.auto_stats();
        CHECK(golden && fresh_equal(seq));
        CHECK(as.mtp_accepted == 0 && as.mtp2_steps == 0);
        CHECK(as.mtp_cooldowns > 0 && as.mtp_probes > 0 && as.plain_steps > 0);
        std::printf("    auto greedy, never-accepted MTP + default depth-2 gate: transcript %s golden; mtp steps %llu, "
                    "depth-2 drafts %llu, cooldowns %llu, probes %llu, plain %llu\n",
                    golden ? "==" : "!=", (unsigned long long)as.mtp_drafted_steps, (unsigned long long)as.mtp2_steps,
                    (unsigned long long)as.mtp_cooldowns, (unsigned long long)as.mtp_probes,
                    (unsigned long long)as.plain_steps);
    }
    {
        auto run = [&](uint64_t seed) {
            const SamplerParams sp;
            LookupSession sess(m, 0, sp, 3, 1);
            Sampler first(sp, 3);
            std::vector<int32_t> seq = sess.start(prompt, first);
            MtpDecoder dec(sess, V, seed, 4);
            while (seq.size() < prompt.size() + 20) dec.step(seq);
            CHECK(fresh_equal(seq));
            return seq;
        };
        const std::vector<int32_t> a = run(42), b = run(42), c = run(43);
        CHECK(a == b && a != c);
        std::printf("    sampled lookup: seed 42 twice -> identical %zu tokens, seed 43 differs; caches == fresh prefill\n", a.size());
    }
    {
        const SamplerParams greedy{0.f, 1.f, 0.f};
        MtpSession sess(m, 0, greedy, 7);
        Sampler first(greedy, 1);
        std::vector<int32_t> seq = sess.start(prompt, first);
        OracleDraft od(g.seq, V);
        MtpDecoder dec(od, static_cast<TargetVerifier&>(sess), V, 5, kMaxDraft);
        while (seq.size() + 1 < g.seq.size()) dec.step(seq);
        const size_t ov = std::min(seq.size(), g.seq.size());
        CHECK(ov + 1 >= g.seq.size() && std::equal(seq.begin(), seq.begin() + long(ov), g.seq.begin()));
        const MtpStats& st = dec.stats();
        CHECK(st.all_accept_steps > 0 && st.accept_len_hist[1] > 0 && sess.reforwards() > 0);
        CHECK(fresh_equal(seq));
        std::printf("    oracle drafts depth %d through SpecTarget: %llu steps, all-accept %llu, k=1 %llu, rollbacks %llu; "
                    "transcript == golden, caches == fresh prefill\n",
                    kMaxDraft, (unsigned long long)st.steps, (unsigned long long)st.all_accept_steps,
                    (unsigned long long)st.accept_len_hist[1], (unsigned long long)sess.reforwards());
    }
}

// ---- MTP gate (perf-verify-gate round, core/spec_gate.hpp) --------------------------------
// (a) default config == the pre-round AutoSession gate arithmetic (reference copy below), every
//     state bit over random outcome / low-confidence / probe sequences;
// (b) static gate on synthetic outcome sequences: never-accepted d1 closes at the 5th
//     observation, cooldown 1 window then x2 backoff, re-probe resets the priors;
// (c) live calibration with synthetic timings: baseline after calib_min_plain plain samples,
//     d1 cost converges to the measured ratio, the d2 fallback scales d1, stalls are clamped,
//     acceptance 0.5 stays open on the static costs but closes at a measured 2.5x verify cost,
//     plain reference cadence; calibrate off ignores timings.
struct LegacyMtpGate {   // model.cpp AutoSession gate before the round (09ed57e), verbatim math
    bool active = true;
    int cd_until = 0, cooldown = 32, obs = 0, fail_streak = 0;
    double acc = 0.62, gain = 1.15, close = 0.88;
    uint64_t probes = 0, cooldowns = 0;
    void disable(int step) {
        active = false;
        const int mult = fail_streak > 0 ? 2 : 1;
        ++fail_streak;
        cd_until = step + cooldown * mult;
        ++cooldowns;
    }
    void begin(int step) {
        if (!active && step >= cd_until) {
            active = true;
            acc = 0.62;
            gain = 1.15;
            obs = 0;
            ++probes;
        }
    }
    void update(int step, int nd, int na, int nt) {
        const double k = nd ? (na > 0 ? 1.0 : 0.0) : 0.0;
        acc = 0.65 * acc + 0.35 * k;
        const double cost = nd >= 2 ? 2.1 : 1.58;
        gain = (1.0 - 0.15) * gain + 0.15 * double(nt) / cost;
        ++obs;
        if (obs >= 4 && gain < close) disable(step);
        else if (obs >= 16 && gain >= 1.0) fail_streak = 0;
    }
};

static void test_spec_gate() {
    // (a) bitwise legacy equivalence, generic and flat prompts
    {
        int mismatches = 0, steps_total = 0, closes = 0;
        for (int flat = 0; flat < 2; ++flat)
            for (uint64_t seed = 1; seed <= 40; ++seed) {
                Rng rng(seed * 7919 + uint64_t(flat));
                const double p_acc = 0.15 + 0.8 * rng.uniform();
                LegacyMtpGate L;
                MtpGate g(SpecGateConfig{}, true, 64 / 2);
                if (flat) {
                    L.active = false;
                    L.cd_until = L.cooldown;
                    L.close = 0.97;
                    g.set_flat_prompt();
                }
                for (int step = 1; step <= 600; ++step) {
                    L.begin(step);
                    g.begin_step(step);
                    if (L.active != g.active()) ++mismatches;
                    if (!L.active) continue;
                    if (L.obs == 0 && rng.uniform() < 0.1) {   // low-confidence probe skip
                        L.disable(step);
                        g.disable(step);
                        continue;
                    }
                    const int nd = (L.acc >= 0.7 && rng.uniform() < 0.5) ? 2 : 1;
                    int na = 0;
                    while (na < nd && rng.uniform() < p_acc) ++na;
                    const int nt = na + 1;
                    const bool was = L.active;
                    L.update(step, nd, na, nt);
                    g.update(step, nd, na, nt);
                    closes += was && !L.active;
                    ++steps_total;
                    if (L.active != g.active() || L.obs != g.obs() || L.gain != g.gain_ema() || L.acc != g.acc_ema() ||
                        L.probes != g.probes() || L.cooldowns != g.cooldowns())
                        ++mismatches;
                }
            }
        CHECK(mismatches == 0 && closes > 0 && steps_total > 1000);
        std::printf("    default MtpGate == pre-round gate: %d MTP updates over 80 random sequences (%d closes), %d state "
                    "mismatches (gain / acceptance EMAs bitwise)\n", steps_total, closes, mismatches);
    }
    // (b) static: never-accepted d1 -> gains 1.0724 1.0065 0.9505 0.9028 0.8623: closes at obs 5
    {
        MtpGate g(SpecGateConfig{}, true, 32);
        int step = 0, closed_at = -1;
        for (int i = 0; i < 8 && g.active(); ++i) {
            ++step;
            g.begin_step(step);
            g.update(step, 1, 0, 1);
            if (!g.active()) closed_at = g.obs();
        }
        CHECK(closed_at == 5 && g.cooldowns() == 1 && std::fabs(g.gain_ema() - 0.86235) < 1e-4);
        // cooldown: closed at step 5 -> re-probe at step 5 + 32 = 37, priors reset
        bool early = false;
        for (int s2 = step + 1; s2 < step + 32; ++s2) early |= g.begin_step(s2);
        CHECK(!early && g.begin_step(step + 32) && g.active() && g.gain_ema() == MtpGate::kGainPrior && g.obs() == 0 &&
              g.acc_ema() == MtpGate::kAccPrior && g.probes() == 1);
        // a second failure backs off x2: closes at the 5th observation (step 42) -> next probe at 42 + 64
        step += 32;
        for (int i = 0; i < 5; ++i) g.update(++step, 1, 0, 1);
        CHECK(!g.active() && g.cooldowns() == 2 && !g.begin_step(step + 63) && g.begin_step(step + 64));
        // backoff_max 4: consecutive failures wait 32, 64, 128, 128 steps (default 2: 32, 64, 64)
        {
            SpecGateConfig b4;
            b4.backoff_max = 4;
            MtpGate gb(b4, true, 32), gd(SpecGateConfig{}, true, 32);
            std::vector<int> waits_b, waits_d;
            for (MtpGate* x : {&gb, &gd}) {
                int st2 = 0;
                for (int k = 0; k < 4; ++k) {
                    while (x->active()) x->update(++st2, 1, 0, 1);
                    const int closed = st2;
                    while (!x->begin_step(++st2)) {}
                    (x == &gb ? waits_b : waits_d).push_back(st2 - closed);
                }
            }
            CHECK((waits_b == std::vector<int>{32, 64, 128, 128}) && (waits_d == std::vector<int>{32, 64, 64, 64}));
        }
        // a model without an MTP head never opens
        MtpGate none(SpecGateConfig{}, false, 32);
        CHECK(!none.active() && !none.begin_step(1000) && !none.want_plain_reference(1000));
        // acceptance 1 at d1 (2 tokens / 1.58 = 1.27): stays open indefinitely, fail streak cleared
        MtpGate good(SpecGateConfig{}, true, 32);
        for (int i = 1; i <= 200; ++i) good.update(i, 1, 1, 2);
        CHECK(good.active() && good.cooldowns() == 0 && good.gain_ema() > 1.2);
        std::printf("    static gate: never-accepted d1 closes at observation %d (gain %.4f), re-probe after 32 steps with "
                    "priors reset, 2nd failure waits 64; always-accepted stays open (gain %.3f)\n",
                    closed_at, 0.86235, good.gain_ema());
    }
    // (c) calibration with synthetic timings (plain step 10 ms)
    {
        SpecGateConfig c;
        c.calibrate = true;
        MtpGate g(c, true, 32);
        CHECK(g.cost(1) == 1.58 && g.cost(2) == 2.1 && !g.baseline());
        g.on_mtp_us(1, 25000.0);   // no baseline yet: ignored
        CHECK(g.drafted_samples(1) == 0 && g.cost(1) == 1.58);
        for (int i = 1; i <= 3; ++i) g.on_plain_us(i, 10000.0);
        CHECK(g.baseline() && g.plain_us() == 10000.0);
        // a plain stall (10x) moves the baseline by at most alpha x (2x - 1x)
        g.on_plain_us(4, 100000.0);
        const double after_stall = g.plain_us();
        CHECK(std::fabs(after_stall - 11000.0) < 1e-6);
        g.on_plain_us(5, 10000.0);
        for (int i = 0; i < 40; ++i) g.on_plain_us(6 + i, 10000.0);
        // d1 verify steps at 2.5x: cost converges to 2.5 (each sample clamped to <= 2x the EMA)
        for (int i = 0; i < 80; ++i) g.on_mtp_us(1, 25000.0);
        const double c1 = g.cost(1);
        CHECK(std::fabs(c1 - 2.5) < 0.01);
        // d2 without samples: max(2.1, ratio1 * 2.1 / 1.58) = 3.32
        CHECK(std::fabs(g.cost(2) - c1 * 2.1 / 1.58) < 1e-9);
        // one 10x stall moves the d1 cost by at most alpha x (min(4, 2 x 2.5) - 2.5) ~ 0.15
        const double before = g.cost(1);
        g.on_mtp_us(1, 250000.0);
        CHECK(g.cost(1) - before <= c.calib_alpha * (c.cost_max - before) + 1e-9 && g.cost(1) <= c.cost_max);
        // gate decisions at acceptance 0.5 (tokens 2, 1, 2, 1 ... = 1.5 / step):
        //   static cost 1.58 -> gain ~0.95 > 0.88 stays open; measured 2.5x -> ~0.60 closes
        MtpGate st(SpecGateConfig{}, true, 32);
        int st_close = 0, cal_close = 0;
        for (int i = 1; i <= 60; ++i) {
            st.begin_step(i);
            if (st.active()) {
                st.update(i, 1, i % 2, 1 + i % 2);
                st_close += !st.active();
            }
        }
        MtpGate cg(c, true, 32);
        for (int i = 1; i <= 3; ++i) cg.on_plain_us(i, 10000.0);
        for (int i = 4; i <= 63; ++i) {
            cg.begin_step(i);
            if (!cg.active()) continue;
            cg.on_mtp_us(1, 25000.0);
            cg.update(i, 1, i % 2, 1 + i % 2);
            cal_close += !cg.active();
        }
        CHECK(st_close == 0 && st.active() && cal_close > 0);
        // plain reference cadence: every 16 steps before the baseline, every 64 after; off when not calibrating
        MtpGate r(c, true, 32);
        CHECK(!r.want_plain_reference(15) && r.want_plain_reference(16));
        for (int i = 1; i <= 3; ++i) r.on_plain_us(100 + i, 9000.0);
        CHECK(!r.want_plain_reference(103 + 63) && r.want_plain_reference(103 + 64));
        MtpGate off(SpecGateConfig{}, true, 32);
        for (int i = 1; i <= 10; ++i) off.on_plain_us(i, 10000.0);
        for (int i = 0; i < 10; ++i) off.on_mtp_us(1, 40000.0);
        CHECK(off.cost(1) == 1.58 && off.cost(2) == 2.1 && !off.want_plain_reference(10000) && off.plain_samples() == 0);
        // invalid configs are rejected
        SpecGateConfig bad;
        bad.cost_max = 1.0;
        CHECK(!bad.valid() && SpecGateConfig{}.valid());
        std::printf("    calibration: plain stall clamped (baseline 10 -> %.1f ms), d1 cost -> %.3f at 2.5x, d2 fallback %.3f, "
                    "acceptance 0.5: static gate open (closes %d), calibrated closes %d time(s); plain reference 16 / 64 steps\n",
                    after_stall / 1000.0, c1, c1 * 2.1 / 1.58, st_close, cal_close);
    }
}

// ---- RowPool (SpecTarget::verify's row helpers) -------------------------------------------
//   every index exactly once per run, workers persistent (no growth after the largest n),
//   lowest failing row rethrown after all rows finished, sampler_probs rows bitwise serial;
//   plus a timing of pool vs the pre-round per-row std::thread spawn (informational).
static void test_row_pool() {
    RowPool pool;
    bool ok = true;
    for (int rep = 0; rep < 300; ++rep)
        for (int n = 1; n <= 9; ++n) {
            std::vector<int> hits(size_t(n), 0);
            pool.run(n, [&](int i) { ++hits[size_t(i)]; });
            for (int h : hits) ok &= h == 1;
        }
    CHECK(ok && pool.workers() == 8 && pool.spawned() == 8);
    // exceptions: rows 2 and 5 throw -> row 2's is rethrown, after every row ran
    std::vector<int> ran(7, 0);
    std::string what;
    try {
        pool.run(7, [&](int i) {
            ran[size_t(i)] = 1;
            if (i == 5) throw std::runtime_error("row5");
            if (i == 2) throw std::runtime_error("row2");
        });
    } catch (const std::runtime_error& e) {
        what = e.what();
    }
    CHECK(what == "row2" && std::count(ran.begin(), ran.end(), 1) == 7);
    // the pool is usable after an exception
    int sum = 0;
    std::mutex mu;
    pool.run(4, [&](int i) { std::lock_guard<std::mutex> lk(mu); sum += i; });
    CHECK(sum == 6);
    // sampler_probs rows through the pool == serial, bitwise
    const int V = 4096, R = 8;
    Rng g(77);
    std::vector<float> lg(size_t(R) * V);
    for (float& x : lg) x = float(8.0 * g.uniform() - 4.0);
    const SamplerParams sp{0.8f, 0.95f, 0.01f};
    std::vector<std::vector<float>> ps(R, std::vector<float>(size_t(V))), pp(R, std::vector<float>(size_t(V)));
    std::vector<std::vector<double>> scs(R), scp(R);
    for (int i = 0; i < R; ++i) sampler_probs(lg.data() + size_t(i) * V, V, sp, ps[size_t(i)].data(), &scs[size_t(i)]);
    pool.run(R, [&](int i) { sampler_probs(lg.data() + size_t(i) * V, V, sp, pp[size_t(i)].data(), &scp[size_t(i)]); });
    bool same = true;
    for (int i = 0; i < R; ++i) same &= std::memcmp(ps[size_t(i)].data(), pp[size_t(i)].data(), size_t(V) * 4) == 0;
    CHECK(same);
    // timing at the real vocabulary (262144), rows 2 / 3 / 4: spawn per row (pre-round) vs pool vs serial
    {
        const int VR = 262144, REPS = 12;
        std::vector<float> big(size_t(4) * VR);
        for (float& x : big) x = float(16.0 * g.uniform() - 8.0);
        std::vector<std::vector<float>> out(4, std::vector<float>(size_t(VR)));
        std::vector<std::vector<double>> scr(4);
        const SamplerParams s1;   // temp 1, top_p 1, min_p 0.005 (engine defaults)
        auto row = [&](int i) { sampler_probs(big.data() + size_t(i) * VR, VR, s1, out[size_t(i)].data(), &scr[size_t(i)]); };
        auto best_us = [&](const std::function<void()>& f) {
            double best = 1e30;
            for (int r = 0; r < REPS; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                f();
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
            return best;
        };
        RowPool tp;
        std::printf("    verify rows sampler_probs, V 262144 (best of %d), us: ", REPS);
        for (int n = 2; n <= 4; ++n) {
            const double spawn = best_us([&] {
                std::vector<std::thread> ws;
                for (int i = 1; i < n; ++i) ws.emplace_back([&, i] { row(i); });
                row(0);
                for (auto& t : ws) t.join();
            });
            const double pooled = best_us([&] { tp.run(n, row); });
            const double serial = best_us([&] { for (int i = 0; i < n; ++i) row(i); });
            std::printf("n%d spawn %.0f / pool %.0f / serial %.0f%s", n, spawn, pooled, serial, n < 4 ? "; " : "\n");
        }
        // overhead only (empty rows): what the spawn costs per verify, independent of V
        const auto empty = [](int) {};
        const double sp_us = best_us([&] {
            std::vector<std::thread> ws;
            for (int i = 1; i < 3; ++i) ws.emplace_back([&, i] { empty(i); });
            for (auto& t : ws) t.join();
        });
        const double po_us = best_us([&] { tp.run(3, empty); });
        std::printf("    fan-out overhead, 3 rows, empty work: spawn+join %.1f us, pool %.1f us\n", sp_us, po_us);
    }
    std::printf("    RowPool: n = 1..9 x 300 runs each index once, %d persistent workers (spawned %llu), lowest failing row "
                "rethrown after all ran, sampler_probs rows bitwise serial\n",
                pool.workers(), static_cast<unsigned long long>(pool.spawned()));
}

// ---- adaptive spec (--spec auto): lookup + MTP + plain with rolling gating ----------------
//   (a) repetitive prompt: AutoSession greedy == golden, caches == fresh prefill, lookup drafts
//       actually used and promoted to depth > 1;
//   (b) non-repetitive prompt (longer than one cooldown): transcript == golden, caches == fresh
//       prefill -- exercises MTP -> plain transitions and deferred MTP-row flush;
//   (c) sampled: deterministic per seed, caches == fresh prefill.
static void test_auto() {
    WeightStore ws(model_dir());
    const ModelParams p = ModelParams::load(model_dir() + "/params.json");
    const int V = p.vocab_size;
    const LayerSchedule s = schedule_from_manifest(ManifestCensus::from_names(tensor_names(ws), 72));
    const RefModel r{ws, p, s};
    const int N = 24;
    const std::vector<int32_t> base = make_prompt(9, 57, V);
    const Golden g0 = golden_greedy(r, base, 12);
    std::vector<int32_t> prompt = g0.seq;
    prompt.insert(prompt.end(), base.begin(), base.end());
    const Golden g = golden_greedy(r, prompt, N);
    NemoModel m(ws, model_dir(), p, small_cfg());
    auto fresh_equal = [&](const std::vector<int32_t>& seq) {
        const int64_t L = m.pos(0);
        if (L != int64_t(seq.size()) - 1) return false;
        m.reset(1);
        m.prefill(std::vector<int32_t>(seq.begin(), seq.begin() + L), 1);
        return m.pos(1) == L && caches_equal(m, 0, 1, L);
    };
    {
        const SamplerParams greedy{0.f, 1.f, 0.f};
        AutoSession sess(m, 0, greedy, 7, 9, 6, 3, 1, 64);
        Sampler first(greedy, 1), plain(greedy, 2);
        std::vector<int32_t> seq = sess.start(prompt, first);
        while (seq.size() < g.seq.size()) sess.step(seq, plain);
        const bool golden = seq.size() >= g.seq.size() && std::equal(g.seq.begin(), g.seq.end(), seq.begin());
        const bool caches = fresh_equal(seq);
        const AutoStats as = sess.auto_stats();
        CHECK(golden && caches);
        CHECK(as.lookup_drafted_steps > 0 && as.lookup_drafted > 0);
        CHECK(as.prompt_repeat_frac >= 0.25 && as.start_lookup_depth > 1);
        std::printf("    auto greedy repetitive: transcript %s golden, caches == fresh %s; lookup steps %llu drafts %llu/%llu, "
                    "mtp steps %llu, plain %llu, start depth %d\n",
                    golden ? "==" : "!=", caches ? "yes" : "NO", (unsigned long long)as.lookup_drafted_steps,
                    (unsigned long long)as.lookup_accepted, (unsigned long long)as.lookup_drafted,
                    (unsigned long long)as.mtp_drafted_steps, (unsigned long long)as.plain_steps, as.start_lookup_depth);
    }
    {
        // perf-prefetch-mtp round: cache-only MTP rows (kv) + selective prefill prefetch (vote 2,
        // top-B 6, first-MoE, filter from 4 tokens) on a second model: the auto transcript is
        // still the golden one and the caches (MTP rows included, via the same session) == fresh.
        EngineConfig c = small_cfg();
        c.mtp_append_kv_only = true;
        c.prefetch_vote = 2;
        c.prefetch_top_b = 6;
        c.prefetch_vote_min_n = 4;
        c.prefetch_first_moe = true;
        NemoModel m2(ws, model_dir(), p, c);
        const SamplerParams greedy{0.f, 1.f, 0.f};
        AutoSession sess(m2, 0, greedy, 7, 9, 6, 3, 1, 64);
        Sampler first(greedy, 1), plain(greedy, 2);
        std::vector<int32_t> seq = sess.start(prompt, first);
        while (seq.size() < g.seq.size()) sess.step(seq, plain);
        const bool golden = seq.size() >= g.seq.size() && std::equal(g.seq.begin(), g.seq.end(), seq.begin());
        const int64_t L = m2.pos(0);
        m2.reset(1);
        m2.prefill(std::vector<int32_t>(seq.begin(), seq.begin() + L), 1);
        const bool caches = m2.pos(1) == L && caches_equal(m2, 0, 1, L);
        CHECK(golden && caches && m2.arena().check_invariants().empty());
        std::printf("    auto greedy repetitive, mtp_append kv + vote 2 / top-B 6 / first-MoE: transcript %s golden, "
                    "caches == fresh %s\n", golden ? "==" : "!=", caches ? "yes" : "NO");
    }
    {
        const SamplerParams greedy{0.f, 1.f, 0.f};
        const std::vector<int32_t> rp = make_prompt(8, 123, V);
        const Golden rg = golden_greedy(r, rp, 48);
        AutoSession sess(m, 0, greedy, 11, 13, 6, 3, 1, 8);
        Sampler first(greedy, 3), plain(greedy, 4);
        std::vector<int32_t> seq = sess.start(rp, first);
        while (seq.size() < rg.seq.size()) sess.step(seq, plain);
        const bool golden = seq.size() >= rg.seq.size() && std::equal(rg.seq.begin(), rg.seq.end(), seq.begin());
        const bool caches = fresh_equal(seq);
        const AutoStats as = sess.auto_stats();
        CHECK(golden && caches);
        std::printf("    auto greedy non-repetitive: transcript %s golden, caches == fresh %s; lookup steps %llu, mtp steps %llu, "
                    "plain %llu, probes mtp %llu, cooldowns mtp %llu\n",
                    golden ? "==" : "!=", caches ? "yes" : "NO", (unsigned long long)as.lookup_drafted_steps,
                    (unsigned long long)as.mtp_drafted_steps, (unsigned long long)as.plain_steps,
                    (unsigned long long)as.mtp_probes, (unsigned long long)as.mtp_cooldowns);
    }
    {
        // Adaptive MTP depth 2 (q_top gate): the second chained draft + 3-row verify keep the
        // greedy transcript == golden and the KV/indexer/GDP caches == fresh prefill, including
        // partial-accept rollbacks of the 2-token draft.
        const SamplerParams greedy{0.f, 1.f, 0.f};
        const std::vector<int32_t> rp = make_prompt(8, 123, V);
        const Golden rg = golden_greedy(r, rp, 48);
        // mtp_d2_min_acc 0: force depth 2 (the synthetic MTP head never lands a draft, so the
        // default acceptance gate would keep every step at depth 1 -- checked below).
        AutoSession sess(m, 0, greedy, 11, 13, 6, 3, 1, 8, 0.01f, 0.0f, 0.0f);
        Sampler first(greedy, 3), plain(greedy, 4);
        std::vector<int32_t> seq = sess.start(rp, first);
        while (seq.size() < rg.seq.size()) sess.step(seq, plain);
        const bool golden = seq.size() >= rg.seq.size() && std::equal(rg.seq.begin(), rg.seq.end(), seq.begin());
        const bool caches = fresh_equal(seq);
        const AutoStats as = sess.auto_stats();
        CHECK(golden && caches);
        CHECK(as.mtp2_steps > 0);
        std::printf("    auto greedy non-repetitive (adaptive MTP depth 2): transcript %s golden, caches == fresh %s; "
                    "mtp steps %llu, depth-2 drafts %llu, drafted %llu accepted %llu\n",
                    golden ? "==" : "!=", caches ? "yes" : "NO", (unsigned long long)as.mtp_drafted_steps,
                    (unsigned long long)as.mtp2_steps, (unsigned long long)as.mtp_drafted,
                    (unsigned long long)as.mtp_accepted);
    }
    {
        // Default depth-2 acceptance gate (0.7) + cost gate: an MTP head whose drafts are never
        // accepted stays at depth 1 (no 2nd draft is ever paid for) and is closed by the
        // cost-normalized gain gate (cooldowns, re-probes); the transcript stays golden.
        const SamplerParams greedy{0.f, 1.f, 0.f};
        const std::vector<int32_t> rp = make_prompt(8, 123, V);
        const Golden rg = golden_greedy(r, rp, 48);
        AutoSession sess(m, 0, greedy, 11, 13, 6, 3, 1, 8, 0.01f, 0.0f);
        Sampler first(greedy, 3), plain(greedy, 4);
        std::vector<int32_t> seq = sess.start(rp, first);
        while (seq.size() < rg.seq.size()) sess.step(seq, plain);
        const bool golden = seq.size() >= rg.seq.size() && std::equal(rg.seq.begin(), rg.seq.end(), seq.begin());
        const AutoStats as = sess.auto_stats();
        CHECK(golden && fresh_equal(seq));
        CHECK(as.mtp_accepted == 0 && as.mtp2_steps == 0);
        CHECK(as.mtp_cooldowns > 0 && as.mtp_probes > 0 && as.plain_steps > 0);
        std::printf("    auto greedy, never-accepted MTP + default depth-2 gate: transcript %s golden; mtp steps %llu, "
                    "depth-2 drafts %llu, cooldowns %llu, probes %llu, plain %llu\n",
                    golden ? "==" : "!=", (unsigned long long)as.mtp_drafted_steps, (unsigned long long)as.mtp2_steps,
                    (unsigned long long)as.mtp_cooldowns, (unsigned long long)as.mtp_probes,
                    (unsigned long long)as.plain_steps);
    }
    {
        // Live cost calibration (perf-verify-gate round) on a fake clock: +1000 us per read, so a
        // plain step measures 1000 us and an MTP step 2000 us (2.0x; the deferred-row flush is
        // excluded). Greedy stays golden with caches == fresh prefill; the gate's d1 cost moves
        // from 1.58 toward 2.0; sampled runs are deterministic for a deterministic clock.
        const SamplerParams greedy{0.f, 1.f, 0.f};
        const std::vector<int32_t> rp = make_prompt(8, 123, V);
        const Golden rg = golden_greedy(r, rp, 48);
        SpecGateConfig gc;
        gc.calibrate = true;
        AutoSession sess(m, 0, greedy, 11, 13, 6, 3, 1, 8, 0.01f, 0.0f, 0.7f, gc);
        double clk = 0.0;
        sess.set_clock_for_test([&clk] { return clk += 1000.0; });
        Sampler first(greedy, 3), plain(greedy, 4);
        std::vector<int32_t> seq = sess.start(rp, first);
        while (seq.size() < rg.seq.size()) sess.step(seq, plain);
        const bool golden = seq.size() >= rg.seq.size() && std::equal(rg.seq.begin(), rg.seq.end(), seq.begin());
        const AutoStats as = sess.auto_stats();
        CHECK(golden && fresh_equal(seq));
        CHECK(as.mtp_calibrated && as.calib_plain_samples >= 3 && as.plain_step_us == 1000.0);
        CHECK(as.calib_d1_samples > 0 && as.mtp_cost_d1 > 1.58 && as.mtp_cost_d1 <= 2.0 + 1e-9);
        CHECK(sess.mtp_gate().cost(2) >= 2.1);
        auto run_cal = [&](uint64_t seed) {
            const SamplerParams sp;
            AutoSession s2(m, 0, sp, seed + 7, seed, 6, 3, 1, 8, 0.6f, 0.35f, 0.7f, gc);
            double c2 = 0.0;
            s2.set_clock_for_test([&c2] { return c2 += 1000.0; });
            Sampler f2(sp, 3), p2(sp, 4);
            std::vector<int32_t> q = s2.start(prompt, f2);
            while (q.size() < prompt.size() + 20) s2.step(q, p2);
            CHECK(fresh_equal(q));
            return q;
        };
        const bool cal_det = run_cal(42) == run_cal(42);
        CHECK(cal_det);
        std::printf("    auto greedy, live cost calibration (fake clock, 2.0x): transcript %s golden; plain samples %llu (refs %llu), "
                    "d1 samples %llu, cost d1 %.3f d2 %.3f, mtp steps %llu, cooldowns %llu; sampled deterministic %s\n",
                    golden ? "==" : "!=", (unsigned long long)as.calib_plain_samples, (unsigned long long)as.calib_plain_refs,
                    (unsigned long long)as.calib_d1_samples, as.mtp_cost_d1, as.mtp_cost_d2,
                    (unsigned long long)as.mtp_drafted_steps, (unsigned long long)as.mtp_cooldowns, cal_det ? "yes" : "NO");
    }
    {
        // Default gate config: the summary reports the static costs / generic close threshold.
        const SamplerParams greedy{0.f, 1.f, 0.f};
        AutoSession sess(m, 0, greedy, 11, 13, 6, 3, 1, 8);
        CHECK(sess.auto_stats().mtp_cost_d1 == 1.58 && sess.auto_stats().mtp_cost_d2 == 2.1 &&
              !sess.auto_stats().mtp_calibrated && sess.auto_stats().mtp_gain_close == 0.88);
        SpecGateConfig bad;
        bad.calib_alpha = 0.0;
        CHECK_THROWS(AutoSession(m, 0, greedy, 11, 13, 6, 3, 1, 8, 0.f, 0.f, 0.7f, bad));
    }
    {
        auto run = [&](uint64_t seed) {
            const SamplerParams sp;
            AutoSession sess(m, 0, sp, seed + 7, seed, 6, 3, 1, 8);
            Sampler first(sp, 3), plain(sp, 4);
            std::vector<int32_t> seq = sess.start(prompt, first);
            while (seq.size() < prompt.size() + 20) sess.step(seq, plain);
            CHECK(fresh_equal(seq));
            return seq;
        };
        const std::vector<int32_t> a = run(42), b = run(42), c = run(43);
        CHECK(a == b && a != c);
        std::printf("    auto sampled: seed 42 twice -> identical %zu tokens, seed 43 differs; caches == fresh prefill\n", a.size());
    }
}

// ---- --spec auto prefix resume (perf-prefix-auto) ----------------------------------------
// tests/auto_resume_check.hpp on CPU for both synthetic MTP heads (eagle-style default and the
// checkpoint-shaped megatron + shortcut head): resumed == fresh, bitwise, on paths a / b,
// greedy + sampled, after an interrupt, and the contract's rejections. Plus: a resumed greedy
// transcript == the reference golden (plain decoding of the same prompt), and the prefix
// bank's memory contract (one extra GDP slot stride per slot, only when configured).
static void test_auto_resume() {
    const std::vector<std::string> dirs = {model_dir(), mtpreal_dir()};
    for (const std::string& dir : dirs) {
        WeightStore ws(dir);
        const ModelParams p = ModelParams::load(dir + "/params.json");
        const int V = p.vocab_size;
        StopAtObserver stop;
        EngineConfig c = small_cfg();
        c.gdp_prefix_bank = true;
        c.observer = &stop;
        NemoModel m(ws, dir, p, c);
        CHECK(m.has_mtp() && m.prefix_snapshots());
        std::printf("    [%s]\n", dir == model_dir() ? "default MTP head" : "checkpoint-shaped MTP head");
        CHECK(auto_resume_matches_fresh(m, make_prompt(20, 71, V), make_prompt(21, 72, V), &stop));
        if (dir != model_dir()) continue;
        // memory contract: 2 banks by default (live + verify scratch), 3 with the prefix bank
        NemoModel plain(ws, dir, p, small_cfg());
        CHECK(plain.gdp_state().n_slots() == 2 * 2 && m.gdp_state().n_slots() == 3 * 2);
        CHECK(!plain.prefix_snapshots());
        CHECK_THROWS(plain.snapshot_prefix(0));
        CHECK_THROWS(plain.restore_prefix(0));
        std::printf("    prefix bank: GDP slots %d -> %d (+%llu B per KV slot); without it snapshot_prefix throws\n",
                    plain.gdp_state().n_slots(), m.gdp_state().n_slots(), (unsigned long long)m.gdp_state().slot_stride());
        // resumed greedy == reference golden of the full prompt (plain decoding semantics)
        const LayerSchedule s = schedule_from_manifest(ManifestCensus::from_names(tensor_names(ws), 72));
        const RefModel r{ws, p, s};
        const SamplerParams greedy{0.f, 1.f, 0.f};
        const std::vector<int32_t> p1 = make_prompt(17, 73, V);
        AutoSession s1(m, 0, greedy, 11, 13, 6, 3, 1, 8, 0.01f, 0.0f, 0.0f);
        Sampler f1(greedy, 1), pl1(greedy, 2);
        std::vector<int32_t> seq = s1.start(p1, f1);
        while (seq.size() < p1.size() + 7) s1.step(seq, pl1);
        std::vector<float> ph;
        std::vector<int32_t> pt;
        s1.take_pending(ph, pt);
        if (!pt.empty()) m.mtp_append(0, ph.data(), pt.data(), int(pt.size()));
        std::vector<int32_t> P2(seq.begin(), seq.end() - 1);
        const size_t R = P2.size();
        const std::vector<int32_t> tail = make_prompt(11, 74, V);
        P2.insert(P2.end(), tail.begin(), tail.end());
        const int N = 14;
        const Golden g = golden_greedy(r, P2, N);
        AutoSession s2(m, 0, greedy, 11, 13, 6, 3, 1, 8, 0.01f, 0.0f, 0.0f);
        Sampler f2(greedy, 1), pl2(greedy, 2);
        std::vector<int32_t> seq2 = s2.start(P2, f2, R);
        while (seq2.size() < g.seq.size()) s2.step(seq2, pl2);
        const bool golden = std::equal(g.seq.begin(), g.seq.end(), seq2.begin());
        CHECK(golden);
        std::printf("    resumed greedy (reuse %zu of %zu, %d new tokens) %s reference golden; drafted %llu, accepted %llu\n", R,
                    P2.size(), N, golden ? "==" : "!=", (unsigned long long)s2.stats().drafted,
                    (unsigned long long)s2.stats().accepted);
        m.reset(0);
    }
}

// ---- MTP chaining contract (lever 1 regression) -----------------------------------------
// Checkpoint-shaped MTP head (params mtp: norm_strategy megatron, shortcut_moe true -- the
// released NemoChonk params.json) against the independent RefModel::MtpRef (fork
// mistral_large5/nvidia/mtp.py + vLLM target_dependent_ar/speculator.py), pinning:
//   * the first draft reads the trunk's post-final-norm hidden h_{L-2} and token seq[L-1];
//   * row input [norm_e(embed(tok)) ; norm_h(h)] -> mtp_linear;
//   * shortcut MoE routes (and down-projects) shortcut_norm(PRE-attention residual);
//   * depth j > 1 chains the previous step's post-mtp_norm hidden + its draft token;
//   * the pre-fix variant (shortcut after attention) and a swapped concat are detectably wrong;
//   * mtp_forward over n rows == n mtp_step calls (bitwise); sampled decode with the GDP-replay
//     rollback leaves caches == a fresh prefill.
static void test_mtp_contract() {
    WeightStore ws(mtpreal_dir());
    const ModelParams p = ModelParams::load(mtpreal_dir() + "/params.json");
    CHECK(p.mtp_norm_strategy == "megatron" && p.mtp_shortcut_moe);
    const int V = p.vocab_size, D = p.dim;
    const LayerSchedule s = schedule_from_manifest(ManifestCensus::from_names(tensor_names(ws), 72));
    const RefModel r{ws, p, s};
    NemoModel m(ws, mtpreal_dir(), p, small_cfg());
    const SamplerParams greedy{0.f, 1.f, 0.f};
    MtpSession sess(m, 0, greedy, 7);
    Sampler first(greedy, 1);
    const std::vector<int32_t> seq = sess.start(make_prompt(3, 57, V), first);   // MTP rows 0..1
    const int64_t L = int64_t(seq.size());
    std::vector<float> rh;   // reference trunk hiddens of the forwarded prefix seq[0..L-2]
    r.run(std::vector<int32_t>(seq.begin(), seq.end() - 1), &rh);
    auto rel = [](const float* a, const float* b, int n) {
        double num = 0.0, den = 0.0;
        for (int i = 0; i < n; ++i) { num = std::max(num, double(std::fabs(a[i] - b[i]))); den = std::max(den, double(std::fabs(b[i]))); }
        return den > 0.0 ? num / den : num;
    };
    const double e_h = rel(m.last_hidden(0).data(), rh.data() + size_t(L - 2) * D, D);
    CHECK(e_h < 1e-5);
    // Reference MTP KV: the prompt rows (h_{t-1}, x_t), t = 1..L-2.
    RefModel::MtpRef base{r, {}, {}, 0};
    std::vector<float> lg(static_cast<size_t>(V)), hn(static_cast<size_t>(D)), elg(lg), ehn(hn);
    for (int64_t t = 1; t <= L - 2; ++t) base.row(rh.data() + size_t(t - 1) * D, seq[size_t(t)], lg.data(), hn.data());
    CHECK(m.mtp_len(0) == L - 2);
    // (a) 3-deep chain: engine mtp_step (own chained hidden) vs reference (own chained hidden)
    DraftProposal d;
    sess.propose(seq, 3, d);
    CHECK(d.n == 3);
    m.mtp_truncate(0, L - 2);
    RefModel::MtpRef mr = base;
    std::vector<float> h(rh.begin() + std::ptrdiff_t(size_t(L - 2) * D), rh.begin() + std::ptrdiff_t(size_t(L - 1) * D)),
        eh = m.last_hidden(0);
    int32_t tok = seq.back();
    double e_lg = 0.0;
    bool toks = true;
    for (int j = 0; j < 3; ++j) {
        mr.row(h.data(), tok, lg.data(), hn.data());
        m.mtp_step(0, eh.data(), tok, elg.data(), ehn.data());
        e_lg = std::max(e_lg, rel(elg.data(), lg.data(), V));
        toks &= d.tokens[j] == argmax(lg.data(), V) && d.tokens[j] == argmax(elg.data(), V);
        h = hn;
        eh = ehn;
        tok = d.tokens[j];
    }
    CHECK(e_lg < 1e-4 && toks);
    // (b) sensitivity: the pre-fix shortcut input and a swapped concat break depth 1
    double e_bad[2] = {0.0, 0.0};
    const unsigned bad[2] = {NemoModel::kMtpDbgShortcutPostAttn, NemoModel::kMtpDbgSwapConcat};
    {
        RefModel::MtpRef m1 = base;
        m1.row(rh.data() + size_t(L - 2) * D, seq.back(), lg.data(), hn.data());
    }
    for (int b = 0; b < 2; ++b) {
        m.set_mtp_debug(bad[b]);
        m.mtp_truncate(0, L - 2);
        m.mtp_step(0, m.last_hidden(0).data(), seq.back(), elg.data(), ehn.data());
        e_bad[b] = rel(elg.data(), lg.data(), V);
        CHECK(e_bad[b] > 1e-2);
    }
    m.set_mtp_debug(0);
    // (c) one batched MTP pass over the prompt rows == row-by-row (bitwise)
    std::vector<float> lb(static_cast<size_t>(V)), ls(lb);
    m.mtp_truncate(0, 0);
    m.mtp_forward(0, rh.data(), seq.data() + 1, int(L - 2), nullptr, nullptr);
    m.mtp_step(0, rh.data() + size_t(L - 2) * D, seq.back(), lb.data(), ehn.data());
    m.mtp_truncate(0, 0);
    for (int64_t t = 1; t <= L - 2; ++t) m.mtp_step(0, rh.data() + size_t(t - 1) * D, seq[size_t(t)], ls.data(), ehn.data());
    m.mtp_step(0, rh.data() + size_t(L - 2) * D, seq.back(), ls.data(), ehn.data());
    CHECK(lb == ls);
    // (d) sampled decode on this head: GDP-replay rollback keeps caches == a fresh prefill
    const SamplerParams sp;
    MtpSession ss(m, 0, sp, 11);
    Sampler f2(sp, 3);
    std::vector<int32_t> sq = ss.start(make_prompt(3, 58, V), f2);
    MtpDecoder dec(ss, V, 12, 3);
    while (sq.size() < 3 + 20) dec.step(sq);
    const int64_t P = m.pos(0);
    m.reset(1);
    m.prefill(std::vector<int32_t>(sq.begin(), sq.begin() + P), 1);
    CHECK(caches_equal(m, 0, 1, P) && m.mtp_len(0) == P - 1);
    std::printf("    megatron+shortcut head: first-draft h == ref trunk post-norm h (rel %.1e); 3-deep chain logits vs ref rel %.1e,"
                " greedy drafts == ref: %s\n", e_h, e_lg, toks ? "yes" : "NO");
    std::printf("    detectably wrong: pre-fix shortcut-after-attention rel %.2f, swapped [h;e] rel %.2f; batched MTP rows == "
                "row-by-row: %s\n", e_bad[0], e_bad[1], lb == ls ? "yes" : "NO");
    std::printf("    sampled decode (%llu steps, %llu rollbacks): caches == fresh prefill of %lld tokens: %s\n",
                (unsigned long long)dec.stats().steps, (unsigned long long)ss.reforwards(), (long long)P,
                caches_equal(m, 0, 1, P) ? "yes" : "NO");
}

// ---- chat template ---------------------------------------------------------------------
static void test_chat_template() {
    NemoTokenizer tok(tekken_path());
    CHECK(tok.vocab_size() == 2048);
    uint32_t id = 0;
    CHECK(tok.bos_id() == 1 && tok.eos_id() == 2);
    CHECK(tok.special_id("[INST]", &id) && id == 3);
    CHECK(tok.special_id("[THINK]", &id) && id == 34);
    chat::TemplateConfig cfg;
    cfg.default_reasoning_effort = "high";
    cfg.allowed_reasoning_efforts = {"low", "high", "max"};
    chat::ChatTemplate ct(tok, cfg);
    using chat::Message;
    const std::string S = "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]";
    auto R = [&](const chat::Request& rq, bool gen = true) { return ct.render(ct.encode(rq, gen).ids); };

    // 1. system + multi-turn (MC test_v15.py:327-329), training form
    chat::Request r1;
    r1.messages = {Message::system("SYSTEM"), Message::user("a"), Message::assistant("b"), Message::user("c"), Message::assistant("d")};
    CHECK(R(r1, false) == "<s>[SYSTEM_PROMPT]SYSTEM[/SYSTEM_PROMPT]" + S + "[INST]a[/INST]b</s>[INST]c[/INST]d</s>");
    CHECK_THROWS(ct.encode(r1, true));   // generation: last must be user/tool or a prefix
    // 1b. prefix continuation (MC _SHARED_SYSTEM_MESSAGE_PREFIXED_FINAL_TEXT), trailing spaces stripped
    r1.messages.back() = Message::assistant("d  ");
    r1.messages.back().prefix = true;
    CHECK(R(r1) == "<s>[SYSTEM_PROMPT]SYSTEM[/SYSTEM_PROMPT]" + S + "[INST]a[/INST]b</s>[INST]c[/INST]d");

    // 2. image (MC test_v15.py:430): text then a 4x4 image, patch 2, merge 1 -> image first
    {
        chat::TemplateConfig ic = cfg;
        ic.image = chat::ImageConfig{2, 1024, 1};
        chat::ChatTemplate ct2(tok, ic);
        chat::Request r2;
        Message u;
        u.content = {chat::Chunk::text_("a"), chat::Chunk::image(4, 4)};
        r2.messages = {u};
        const chat::Encoded e = ct2.encode(r2);
        CHECK(ct2.render(e.ids) == "<s>" + S + "[INST][IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]a[/INST]");
        CHECK(e.images.size() == 1 && e.images[0].width_tokens == 2 && e.images[0].height_tokens == 2 &&
              e.ids[e.images[0].offset] == 10 && e.ids[e.images[0].offset + 2] == 12 && e.ids[e.images[0].offset + 5] == 13);
    }
    // 2b. real image config (patch 14, max 1540, merge 2) grid arithmetic
    int wt, ht, rw, rh;
    chat::ChatTemplate::image_grid(chat::ImageConfig{}, 1024, 768, &wt, &ht, &rw, &rh);
    CHECK(wt == 37 && ht == 28 && rw == 1036 && rh == 784);            // 28 x 38 = 1064 tokens
    chat::ChatTemplate::image_grid(chat::ImageConfig{}, 3000, 1000, &wt, &ht, &rw, &rh);
    CHECK(wt == 55 && ht == 19);                                       // downscaled to 1540 x 513
    chat::ChatTemplate::image_grid(chat::ImageConfig{}, 3080, 57, &wt, &ht, nullptr, nullptr);
    CHECK(wt == 55 && ht == 1);                                        // 57/2 = 28.5 -> 28 (half-even), not 29
    // multi-image, text between: order kept, no image-first move
    {
        chat::Request r;
        Message u;
        u.content = {chat::Chunk::image(28, 28), chat::Chunk::text_("x"), chat::Chunk::image(56, 28)};
        r.messages = {u};
        const chat::Encoded e = ct.encode(r);
        CHECK(e.images.size() == 2 && ct.render(e.ids) == "<s>" + S + "[INST][IMG][IMG_END]x[IMG][IMG][IMG_END][/INST]");
    }

    // 3. tools + reasoning effort + generation prompt (MC test_v15.py:1209-1248); tool results
    //    given out of order are re-sorted to the call order (normalize.py:593-602)
    {
        chat::Request r;
        r.tools_json = "[{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"\", \"parameters\": {}}}]";
        Message a1 = Message::assistant("A1");
        a1.tool_calls = {{"c1", "F1", ""}, {"c2", "F2", ""}};
        r.messages = {Message::system("S"), Message::user("U1"), a1, Message::tool("c2", "R2"), Message::tool("c1", "R1"),
                      Message::assistant("A2"), Message::user("U2")};
        CHECK(R(r) == "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS]" + r.tools_json + "[/AVAILABLE_TOOLS]" + S +
                           "[INST]U1[/INST]A1[TOOL_CALLS]F1[ARGS]{}[TOOL_CALLS]F2[ARGS]{}</s>[TOOL_RESULTS]R1[/TOOL_RESULTS]"
                           "[TOOL_RESULTS]R2[/TOOL_RESULTS]A2</s>[INST]U2[/INST]");
    }
    // 4. settings key order with a json_schema (MC test_v15.py:1328-1332)
    {
        chat::Request r;
        r.json_schema = "{\"anyOf\": [{\"type\": \"object\"}, {\"type\": \"array\"}]}";
        r.messages = {Message::user("hi")};
        CHECK(R(r) == "<s>[MODEL_SETTINGS]{\"json_schema\": {\"anyOf\": [{\"type\": \"object\"}, {\"type\": \"array\"}]}, "
                      "\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]hi[/INST]");
        r.reasoning_effort = "max";
        CHECK(ct.settings_json(r).find("\"reasoning_effort\": \"max\"}") != std::string::npos);
        r.reasoning_effort = "medium";                       // not in the model's allowed set
        CHECK_THROWS(ct.encode(r));
    }
    // 5. thinking kept in history; unclosed think has no [/THINK] (MC test_v13.py:193 + V15 settings)
    {
        chat::Request r;
        Message a;
        a.role = chat::Role::Assistant;
        a.content = {chat::Chunk::think("T1"), chat::Chunk::text_("A1")};
        r.messages = {Message::user("a"), a, Message::user("b")};
        CHECK(R(r) == "<s>" + S + "[INST]a[/INST][THINK]T1[/THINK]A1</s>[INST]b[/INST]");
        a.content = {chat::Chunk::think("T2", false)};
        a.prefix = true;
        r.messages = {Message::user("a"), a};
        CHECK(R(r) == "<s>" + S + "[INST]a[/INST][THINK]T2");
    }
    // 6. normalization: user messages merge with "\n\n"; system messages never merge
    {
        chat::Request r;
        r.messages = {Message::system("s1"), Message::system("s2"), Message::user("hello"), Message::user("world")};
        CHECK(R(r) == "<s>[SYSTEM_PROMPT]s1[/SYSTEM_PROMPT][SYSTEM_PROMPT]s2[/SYSTEM_PROMPT]" + S + "[INST]hello\n\nworld[/INST]");
    }
    // 7. no default effort and none requested -> no settings block; mid-conversation system kept in place
    {
        chat::ChatTemplate ct3(tok, chat::TemplateConfig{});
        chat::Request r;
        r.messages = {Message::user("a"), Message::assistant("b"), Message::system("mid"), Message::user("c")};
        CHECK(ct3.render(ct3.encode(r).ids) == "<s>[INST]a[/INST]b</s>[SYSTEM_PROMPT]mid[/SYSTEM_PROMPT][INST]c[/INST]");
    }
    // 8. ids: specials by id, text is plain BPE (a literal "[INST]" in user text is not id 3)
    {
        chat::Request r;
        r.messages = {Message::user("[INST]")};
        const chat::Encoded e = ct.encode(r);
        CHECK(e.ids.front() == 1 && e.ids.back() == 4);
        CHECK(std::count(e.ids.begin(), e.ids.end(), 3u) == 1);
        const std::vector<uint32_t> body = tok.encode("[INST]");
        CHECK(std::search(e.ids.begin(), e.ids.end(), body.begin(), body.end()) != e.ids.end());
        const std::vector<uint32_t> sj = tok.encode("{\"reasoning_effort\": \"high\"}");
        CHECK(std::search(e.ids.begin(), e.ids.end(), sj.begin(), sj.end()) != e.ids.end());   // settings JSON = one text segment
    }
    std::printf("    8 template groups: MC v15 golden strings (system/multiturn/prefix, image grid, tools+results reorder,\n"
                "    settings key order, think history, merging, no-settings, plain-text specials)\n");
}

static void test_chat_to_decode() {
    NemoTokenizer tok(tekken_path());
    chat::TemplateConfig cfg;
    cfg.default_reasoning_effort = "high";
    chat::ChatTemplate ct(tok, cfg);
    chat::Request r;
    r.messages = {chat::Message::system("SYSTEM"), chat::Message::user("hello world")};
    const chat::Encoded e = ct.encode(r);
    std::vector<int32_t> ids(e.ids.begin(), e.ids.end());
    WeightStore ws(model_dir());
    const ModelParams p = ModelParams::load(model_dir() + "/params.json");
    CHECK(int(tok.vocab_size()) == p.vocab_size);
    NemoModel m(ws, model_dir(), p, small_cfg());
    Sampler smp(SamplerParams{}, 2026);
    std::vector<uint32_t> out;
    int32_t t = smp.sample(m.prefill(ids, 0).data(), m.vocab());
    for (int i = 0; i < 8 && uint32_t(t) != tok.eos_id(); ++i) {
        out.push_back(uint32_t(t));
        t = smp.sample(m.decode_step(0, t).data(), m.vocab());
    }
    const std::string text = tok.decode(out, true);
    CHECK(!out.empty());
    std::printf("    prompt \"%s\" (%zu ids) -> sampled %zu ids -> %zu bytes of (synthetic-model) text\n",
                ct.render(e.ids).c_str(), ids.size(), out.size(), text.size());
}

static void test_contracts() {
    WeightStore ws(model_dir());
    const std::string text = synth::params_json(synth::MiniDims{});
    // pattern that disagrees with the manifest: strict -> throw, lenient -> note
    std::string bad = text;
    const size_t at = bad.find("M-M-M*E");
    bad[at + 4] = '*';                              // sublayer 4: 'M' -> '*'
    const ModelParams pb = ModelParams::from_json_text(bad);
    CHECK_THROWS(NemoModel(ws, model_dir(), pb, small_cfg()));
    EngineConfig lenient = small_cfg();
    lenient.strict_pattern = false;
    NemoModel ml(ws, model_dir(), pb, lenient);
    CHECK(!ml.schedule().notes.empty() && ml.schedule().n_dsa == 8);   // manifest still decides
    // n_layers must equal len(pattern) (fork configs/mistral.py:538-542)
    std::string nl = text;
    nl.replace(nl.find("\"n_layers\": 72"), 14, "\"n_layers\": 40");
    CHECK_THROWS(NemoModel(ws, model_dir(), ModelParams::from_json_text(nl), small_cfg()));
    // MoE dims must match the manifest's expert shapes
    std::string md = text;
    md.replace(md.find("\"expert_latent_dim\": 32"), 23, "\"expert_latent_dim\": 64");
    CHECK_THROWS(NemoModel(ws, model_dir(), ModelParams::from_json_text(md), small_cfg()));
    // MQA only
    std::string kvh = text;
    kvh.replace(kvh.find("\"n_kv_heads\": 1"), 15, "\"n_kv_heads\": 2");
    CHECK_THROWS(ModelParams::from_json_text(kvh));
    // capacity / token range
    NemoModel m(ws, model_dir(), ModelParams::from_json_text(text), small_cfg());
    CHECK_THROWS(m.prefill(std::vector<int32_t>(300, 1500), 0));      // > capacity 256
    CHECK_THROWS(m.decode_step(0, 5000));                             // token id >= vocab
    CHECK_THROWS(m.decode_step(7, 1500));                             // bad slot
    std::printf("    strict pattern mismatch throws; lenient keeps the manifest schedule + note:\n      %s\n",
                ml.schedule().notes.empty() ? "" : ml.schedule().notes[0].substr(0, 140).c_str());
}

// =====================================================================================
// vision round (REPORT-vision.md): preprocessing, the tower on the CPU backend against an
// independent double-precision oracle, embedding overrides in prefill. Synthetic only.
// =====================================================================================
static std::string vision_dir() { return g_dir + "/model_vision"; }

static std::vector<float> rand_vec(size_t n, uint64_t seed, float s = 1.f) {
    Rng r(seed);
    std::vector<float> v(n);
    for (float& x : v) {
        double u1 = r.uniform(), u2 = r.uniform();
        if (u1 < 1e-300) u1 = 1e-300;
        x = s * float(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
    return v;
}
static double max_rel(const float* a, const float* ref, size_t n) {   // test_metal_equiv's metric
    double mx = 0, e = 0;
    for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(double(ref[i])));
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs(double(a[i]) - double(ref[i]));
        if (!std::isfinite(d)) return INFINITY;
        e = std::max(e, d / std::max(std::fabs(double(ref[i])), 1e-2 * mx));
    }
    return e;
}

// Keys cubic (A = -0.75), double, written from the formula (not from OpenCV's code).
static double keys(double d) {
    const double A = -0.75, x = std::fabs(d);
    if (x <= 1) return ((A + 2) * x - (A + 3)) * x * x + 1;
    if (x < 2) return ((A * x - 5 * A) * x + 8 * A) * x - 4 * A;
    return 0;
}
static std::vector<double> resize_double(const std::vector<float>& src, int sw, int sh, int dw, int dh) {
    std::vector<double> out(size_t(dw) * size_t(dh) * 3, 0.0);
    for (int y = 0; y < dh; ++y)
        for (int x = 0; x < dw; ++x) {
            const double fx = (x + 0.5) * double(sw) / dw - 0.5, fy = (y + 0.5) * double(sh) / dh - 0.5;
            const int sx = int(std::floor(fx)), sy = int(std::floor(fy));
            for (int j = -1; j <= 2; ++j)
                for (int i = -1; i <= 2; ++i) {
                    const double w = keys(fx - (sx + i)) * keys(fy - (sy + j));
                    const int cx = std::min(std::max(sx + i, 0), sw - 1), cy = std::min(std::max(sy + j, 0), sh - 1);
                    for (int c = 0; c < 3; ++c)
                        out[(size_t(y) * size_t(dw) + size_t(x)) * 3 + size_t(c)] += w * src[(size_t(cy) * size_t(sw) + size_t(cx)) * 3 + size_t(c)];
                }
        }
    return out;
}

static void test_vision_preprocess() {
    // 1. alpha over white: PIL's integer paste blend == exact rounding of the blend for every (src, a)
    int bad = 0;
    for (int a = 0; a < 256; ++a)
        for (int s = 0; s < 256; ++s)
            bad += image::pil_blend(255, uint8_t(s), uint8_t(a)) != int(std::floor((255.0 * (255 - a) + double(s) * a) / 255.0 + 0.5));
    CHECK(bad == 0);
    const uint8_t px[8] = {10, 20, 30, 255, 200, 100, 0, 0};
    const image::Rgb8 c = image::rgba_over_white(px, 2, 1);
    CHECK(c.px == (std::vector<uint8_t>{10, 20, 30, 255, 255, 255}));
    // 2. resize: hand-derived 4 -> 2 golden (Keys at t = 0.5: -3/32, 19/32, 19/32, -3/32; left tap clamped)
    std::vector<float> row;
    for (float v : {0.f, 100.f, 200.f, 255.f}) row.insert(row.end(), {v, v, v});
    const std::vector<float> r2 = image::resize_bicubic(row.data(), 4, 1, 2, 1);
    CHECK(r2.size() == 6 && r2[0] == 40.625f && r2[3] == 236.875f && r2[1] == r2[0] && r2[5] == r2[3]);
    const std::vector<float> same = image::resize_bicubic(row.data(), 4, 1, 4, 1);
    CHECK(same == row);   // cv2: equal sizes -> copy
    // against the double-precision formula, up- and downscale (fp32 rounding only)
    double worst = 0;
    for (auto [sw, sh, dw, dh] : {std::array<int, 4>{13, 9, 28, 28}, std::array<int, 4>{50, 41, 28, 56}, std::array<int, 4>{7, 3, 84, 28}}) {
        std::vector<float> src(size_t(sw) * size_t(sh) * 3);
        Rng r(uint64_t(sw * 100 + sh));
        for (float& v : src) v = float(r.next() % 256);
        const std::vector<float> got = image::resize_bicubic(src.data(), sw, sh, dw, dh);
        const std::vector<double> want = resize_double(src, sw, sh, dw, dh);
        for (size_t i = 0; i < got.size(); ++i) worst = std::max(worst, std::fabs(double(got[i]) - want[i]));
    }
    CHECK(worst < 2e-3);
    // 3. normalize: x/255 (f32) then (x - mean)/std (f64), CHW
    const float hwc[6] = {0.f, 128.f, 255.f, 1.f, 2.f, 3.f};
    const std::vector<float> n = image::normalize_chw(hwc, 2, 1);
    CHECK(n.size() == 6 && n[0] == float((0.0 - image::kMean[0]) / image::kStd[0]) &&
          n[4] == float((double(255.f / 255.0f) - image::kMean[2]) / image::kStd[2]) &&
          n[1] == float((double(1.f / 255.0f) - image::kMean[0]) / image::kStd[0]));
    // 4. patchify: patch (r, c) element (ch, i, j) = chw[ch][r*p + i][c*p + j]
    const int P = 2, W = 6, Hh = 4;
    std::vector<float> chw(size_t(3 * W * Hh));
    for (int ch = 0; ch < 3; ++ch)
        for (int y = 0; y < Hh; ++y)
            for (int x = 0; x < W; ++x) chw[size_t((ch * Hh + y) * W + x)] = float(ch * 10000 + y * 100 + x);
    const std::vector<float> pt = image::patchify(chw.data(), W, Hh, P);
    bool lay = pt.size() == size_t((Hh / P) * (W / P) * 3 * P * P);
    for (int r = 0; r < Hh / P && lay; ++r)
        for (int cc = 0; cc < W / P; ++cc)
            for (int ch = 0; ch < 3; ++ch)
                for (int i = 0; i < P; ++i)
                    for (int j = 0; j < P; ++j)
                        lay = lay && pt[size_t((r * (W / P) + cc) * 3 * P * P + (ch * P + i) * P + j)] == float(ch * 10000 + (r * P + i) * 100 + cc * P + j);
    CHECK(lay);
    // 5. the composed pipeline + the grid (ChatTemplate::image_grid is the single source)
    int wt = 0, ht = 0, rw = 0, rh = 0;
    chat::ChatTemplate::image_grid(chat::ImageConfig{}, 40, 30, &wt, &ht, &rw, &rh);
    CHECK(wt == 2 && ht == 2 && rw == 56 && rh == 56);
    std::vector<uint8_t> rgba(size_t(40 * 30 * 4));
    Rng rr(77);
    for (uint8_t& b : rgba) b = uint8_t(rr.next());
    const std::vector<float> patches = image::preprocess_rgba(rgba.data(), 40, 30, rw, rh, 14);
    const image::Rgb8 rgb = image::rgba_over_white(rgba.data(), 40, 30);
    const std::vector<float> f(rgb.px.begin(), rgb.px.end());
    const std::vector<float> rs = image::resize_bicubic(f.data(), 40, 30, rw, rh);
    const std::vector<float> nn = image::normalize_chw(rs.data(), rw, rh);
    CHECK(patches.size() == size_t(16 * 588) && patches == image::patchify(nn.data(), rw, rh, 14));
    CHECK_THROWS(image::patchify(nn.data(), 55, 56, 14));
    std::printf("    PIL blend exact for all 65536 (src, a); cv2 cubic golden 4->2 = {40.625, 236.875}; resize vs f64 formula max %.2e;\n"
                "    normalize / patchify layout / composed pipeline (40x30 -> 56x56, 16 patches)\n", worst);
}

static void test_vision_params() {
    const VisionParams p = VisionParams::load(vision_dir() + "/params.json");
    CHECK(p.present && p.supported && p.why.empty());
    CHECK(p.hidden == 64 && p.layers == 2 && p.heads == 4 && p.head_dim == 16 && p.intermediate == 128 && p.patch == 14 &&
          p.merge == 2 && p.pre_mm_norm && p.projector == "patch_merge" && !p.adapter_bias && p.gelu_tanh && p.text_dim == 64 &&
          p.image_token_id == 10 && p.image_break_token_id == 12 && p.image_end_token_id == 13 && p.pre_mm_eps == 1e-5f);
    const ModelParams mp = ModelParams::load(vision_dir() + "/params.json");
    CHECK(mp.vision.supported && mp.vision.hidden == 64);
    const VisionParams t = VisionParams::load(model_dir() + "/params.json");   // text-only checkpoint
    CHECK(!t.present && !t.supported);
    CHECK_THROWS(t.require());
    // Unsupported configurations parse (text-only use is unaffected) and explain themselves.
    const std::string base = synth::params_json([] { synth::MiniDims d; d.vis_layers = 2; return d; }());
    auto variant = [&](const std::string& from, const std::string& to) {
        std::string s = base;
        s.replace(s.find(from), from.size(), to);
        return s;
    };
    for (const auto& [from, to] : std::vector<std::pair<std::string, std::string>>{
             {"\"adapter_bias\": false", "\"adapter_bias\": true"},
             {"\"projector_gelu_tanh_approximate\": true", "\"projector_gelu_tanh_approximate\": false"},
             {"\"num_attention_heads\": 4", "\"num_attention_heads\": 8"},   // head_dim 8 is fine
             {"\"num_attention_heads\": 4", "\"num_attention_heads\": 32"},  // head_dim 2: not a multiple of 4
             {"\"mm_projector_id\": \"patch_merge\"", "\"mm_projector_id\": \"mlp\""}}) {
        const std::string js = variant(from, to);
        ModelParams m;
        bool threw = false;
        try {
            m = ModelParams::from_json_text(js);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(!threw);
        const bool ok8 = to == "\"num_attention_heads\": 8";
        CHECK(m.vision.supported == ok8 && (ok8 || !m.vision.why.empty()));
    }
    // and NemoModel loads + runs text on such a checkpoint
    WeightStore ws(vision_dir());
    NemoModel m(ws, vision_dir(), ModelParams::from_json_text(variant("\"adapter_bias\": false", "\"adapter_bias\": true")), small_cfg());
    CHECK(!m.has_vision());
    m.prefill(make_prompt(5, 3, 2048), 0);
    std::vector<float> out(64);
    const std::vector<float> pz(4 * 588, 0.f);
    CHECK_THROWS(m.encode_image(pz.data(), 2, 2, out.data()));
    std::printf("    synthetic config parsed; text-only -> present=false; adapter_bias / erf GELU / head_dim 2 / mlp projector\n"
                "    -> supported=false with a reason, no throw at load, encode_image throws\n");
}

static void test_vision_encoder_cpu() {
    WeightStore ws(vision_dir());
    const VisionParams p = VisionParams::load(vision_dir() + "/params.json");
    VisionModel::Options o1;
    o1.cpu_threads = 1;
    VisionModel::Options o4;
    o4.cpu_threads = 4;
    o4.mm_chunk = 3;     // chunking / FFN slicing must not matter on the CPU either
    o4.ffn_chunk = 5;
    VisionModel v1(ws, p, o1), v4(ws, p, o4);
    auto be = make_cpu_backend();
    double worst = 0;
    for (auto [rows, cols] : {std::pair<int, int>{2, 2}, {4, 4}, {4, 6}, {6, 2}}) {
        const std::vector<float> patches = rand_vec(size_t(rows * cols * 588), uint64_t(rows * 31 + cols), 0.8f);
        const size_t nt = size_t(rows / 2) * size_t(cols / 2) * 64;
        std::vector<float> a(nt), b(nt);
        v1.encode(*be, patches.data(), rows, cols, a.data());
        v4.encode(*be, patches.data(), rows, cols, b.data());
        CHECK(same_bits(a.data(), b.data(), nt));
        const std::vector<float> want = vision_oracle::encode(ws, p, patches.data(), rows, cols);
        const double e = max_rel(a.data(), want.data(), nt);
        worst = std::max(worst, e);
        CHECK(e < 1e-4);
    }
    std::vector<float> out(64);
    const std::vector<float> pz(6 * 588, 0.f);
    CHECK_THROWS(v1.encode(*be, pz.data(), 3, 2, out.data()));   // rows not a multiple of the merge size
    CHECK(v1.ranges().size() >= 1 && v1.weight_bytes() > 0);
    std::printf("    grids 2x2 / 4x4 / 4x6 / 6x2: threads 1 == threads 4 (+ chunk 3, ffn slice 5) BITWISE; vs f64 oracle "
                "(natural order, unfold gather) max rel %.2e\n    workspace %zu B for 4x6; tower ranges %zu, %llu B\n",
                worst, v1.workspace_bytes(4, 6), v1.ranges().size(), (unsigned long long)v1.weight_bytes());
}

static void test_vision_prefill() {
    NemoTokenizer tok(tekken_path());
    chat::ChatTemplate ct(tok, chat::TemplateConfig{});
    WeightStore wsv(vision_dir()), ws0(model_dir());
    const ModelParams pv = ModelParams::load(vision_dir() + "/params.json"), p0 = ModelParams::load(model_dir() + "/params.json");
    NemoModel mv(wsv, vision_dir(), pv, small_cfg()), m0(ws0, model_dir(), p0, small_cfg());
    CHECK(mv.has_vision() && !m0.has_vision());
    const int V = mv.vocab(), D = pv.dim;
    // a) text-only on the vision checkpoint == the text-only checkpoint (tower lazy, never touched)
    const std::vector<int32_t> prompt = make_prompt(20, 99, V);
    const std::vector<float> l0 = m0.prefill(prompt, 0);
    CHECK(same_bits(mv.prefill(prompt, 0).data(), l0.data(), size_t(V)));
    CHECK(!mv.vision_info().loaded && mv.vision_info().images == 0);
    // b) all-null overrides == plain; c) overrides equal to the token's own embedding rows == plain
    mv.reset(0);
    CHECK(same_bits(mv.prefill(prompt, 0, std::vector<const float*>(prompt.size(), nullptr)).data(), l0.data(), size_t(V)));
    const TensorMeta* te = wsv.tensor("tok_embeddings.weight");
    std::vector<std::vector<float>> rows;
    std::vector<const float*> own;
    for (int32_t t : prompt) rows.push_back(ref::to_f32(wsv.data(*te) + size_t(t) * size_t(D) * 2, size_t(D), "BF16"));
    for (const auto& r : rows) own.push_back(r.data());
    mv.reset(0);
    CHECK(same_bits(mv.prefill(prompt, 0, own).data(), l0.data(), size_t(V)));
    CHECK_THROWS(mv.prefill(prompt, 0, std::vector<const float*>(3, nullptr)));
    // d) an image in a chat turn: [IMG] rows from encode_image, chunk-size invariant
    const int iw = 50, ih = 30;
    int wt = 0, ht = 0, rw = 0, rh = 0;
    chat::ChatTemplate::image_grid(chat::ImageConfig{}, iw, ih, &wt, &ht, &rw, &rh);
    std::vector<uint8_t> rgba(size_t(iw * ih * 4));
    Rng rr(5);
    for (uint8_t& b : rgba) b = uint8_t(rr.next());
    const std::vector<float> patches = image::preprocess_rgba(rgba.data(), iw, ih, rw, rh, 14);
    std::vector<float> feats(size_t(wt * ht) * size_t(D));
    mv.reset(0);
    mv.encode_image(patches.data(), rh / 14, rw / 14, feats.data());
    CHECK(mv.vision_info().loaded && mv.vision_info().images == 1 && mv.vision_info().resident_bytes > 0);
    chat::Request req;
    chat::Message u = chat::Message::user("describe");
    u.content.push_back(chat::Chunk::image(iw, ih));
    req.messages = {u};
    const chat::Encoded enc = ct.encode(req);
    CHECK(enc.images.size() == 1 && enc.images[0].width_tokens == wt && enc.images[0].height_tokens == ht);
    const std::vector<int32_t> ids(enc.ids.begin(), enc.ids.end());
    std::vector<const float*> emb(ids.size(), nullptr);
    int n_img = 0;
    for (int y = 0; y < ht; ++y)
        for (int x = 0; x < wt; ++x) {
            const size_t pos = enc.images[0].offset + size_t(y) * size_t(wt + 1) + size_t(x);
            CHECK(ids[pos] == pv.vision.image_token_id);
            emb[pos] = feats.data() + size_t(y * wt + x) * size_t(D);
            ++n_img;
        }
    const std::vector<float> img_logits = mv.prefill(ids, 0, emb);
    EngineConfig c1 = small_cfg(), c64 = small_cfg();
    c1.prefill_chunk = 1;
    c64.prefill_chunk = 64;
    NemoModel m1(wsv, vision_dir(), pv, c1), m64(wsv, vision_dir(), pv, c64);
    CHECK(same_bits(m1.prefill(ids, 0, emb).data(), img_logits.data(), size_t(V)));
    CHECK(same_bits(m64.prefill(ids, 0, emb).data(), img_logits.data(), size_t(V)));
    mv.reset(0);
    const std::vector<float> txt_logits = mv.prefill(ids, 0);   // the same ids with [IMG] token embeddings
    CHECK(!same_bits(txt_logits.data(), img_logits.data(), size_t(V)));
    // decode continues normally after an image prefill
    mv.reset(0);
    mv.prefill(ids, 0, emb);
    const int32_t nxt = int32_t(argmax(img_logits.data(), V));
    mv.decode_step(0, nxt);
    CHECK(mv.pos(0) == int64_t(ids.size()) + 1);
    // e) release + re-encode: bitwise the same features
    mv.release_vision();
    CHECK(!mv.vision_info().loaded);
    std::vector<float> again(feats.size());
    mv.encode_image(patches.data(), rh / 14, rw / 14, again.data());
    CHECK(same_bits(again.data(), feats.data(), feats.size()));
    mv.release_vision();
    std::printf("    text-only on the vision checkpoint == text checkpoint BITWISE (tower untouched); null / own-row overrides\n"
                "    == plain prefill BITWISE; %dx%d image (%d [IMG]) in a chat turn: chunk 1 == 8 == 64 BITWISE, differs from\n"
                "    token embeddings; release + re-encode BITWISE; resident %.1f KB + owned %.1f KB\n",
                wt, ht, n_img, double(mv.vision_info().resident_bytes) / 1e3, double(mv.vision_info().owned_bytes) / 1e3);
}

// =====================================================================================
// prefix checkpoints (perf-prefix-ckpt round): GDP checkpoints at earlier positions of a slot
// =====================================================================================
// KV + indexer rows [0, len) and the whole GDP slot (+ MTP rows [0, mlen)) of (a, sa) vs (b, sb).
static bool state_equal(const NemoModel& a, int sa, const NemoModel& b, int sb, int64_t len) {
    if (a.pos(sa) != len || b.pos(sb) != len) return false;
    for (int l = 0; l < a.kv().n_layers(); ++l) {
        const KVView x = a.kv().view(l, sa, {0, len}), y = b.kv().view(l, sb, {0, len});
        if (std::memcmp(x.k, y.k, size_t(len) * x.row_bytes) || std::memcmp(x.v, y.v, size_t(len) * x.row_bytes)) return false;
    }
    for (int l = 0; l < a.indexer().n_layers(); ++l) {
        const IndexerView x = a.indexer().view(l, sa, {0, len}), y = b.indexer().view(l, sb, {0, len});
        if (std::memcmp(x.key, y.key, size_t(len) * x.key_row_bytes) || std::memcmp(x.scale, y.scale, size_t(len) * 4)) return false;
    }
    const GdpStateStore& g = a.gdp_state();
    const GdpStateStore& h = b.gdp_state();
    for (int l = 0; l < g.n_layers(); ++l)
        if (std::memcmp(g.block(sa, l), h.block(sb, l), g.shape().layer_bytes())) return false;
    const std::vector<float>& ha = a.last_hidden(sa);
    const std::vector<float>& hb = b.last_hidden(sb);
    return ha.size() == hb.size() && same_bits(ha.data(), hb.data(), ha.size());
}
static std::vector<uint8_t> gdp_copy(const NemoModel& m, int slot) {
    const GdpStateStore& g = m.gdp_state();
    return std::vector<uint8_t>(g.block(slot, 0), g.block(slot, 0) + g.slot_stride());
}
static std::vector<int32_t> cat_ids(std::vector<int32_t> a, const std::vector<int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}
static std::vector<int32_t> head_ids(const std::vector<int32_t>& v, size_t n) { return std::vector<int32_t>(v.begin(), v.begin() + long(n)); }

static void test_prefix_checkpoints() {
    WeightStore ws(model_dir());
    const ModelParams p = ModelParams::load(model_dir() + "/params.json");
    const int V = p.vocab_size;
    EngineConfig cfg = small_cfg();   // 2 slots, chunk 8
    cfg.prefix_checkpoints = 3;
    NemoModel m(ws, model_dir(), p, cfg);
    NemoModel ref(ws, model_dir(), p, small_cfg());   // checkpoints off: the plain engine
    // (0) store layout: 2 live + 2 scratch + 2 x 3 checkpoint GDP slots; off = the old 2n
    CHECK(m.gdp_state().n_slots() == 2 * 2 + 2 * 3 && ref.gdp_state().n_slots() == 4);
    CHECK(m.prefix_checkpoint_bytes() == uint64_t(6) * m.gdp_state().slot_stride() && ref.prefix_checkpoint_bytes() == 0);
    CHECK(m.prefix_checkpoint_capacity() == 3 && ref.prefix_checkpoint_capacity() == 0);
    CHECK(m.split_min_piece() == 1);   // CPU: every n takes the same route
    CHECK_THROWS(ref.prefix_checkpoint_save(0));
    CHECK_THROWS(m.prefix_checkpoint_save(0));   // pos 0: nothing forwarded
    auto greedy_tail = [&](NemoModel& x, int slot, int32_t tok, int n) {
        std::vector<float> all;
        for (int i = 0; i < n; ++i) {
            const std::vector<float>& l = x.decode_step(slot, tok);
            all.insert(all.end(), l.begin(), l.end());
            tok = argmax(l.data(), V);
        }
        return all;
    };

    // (1) prefill_split == prefill, bitwise (logits, KV, indexer, GDP, last hidden), with extra
    //     forward boundaries mid-chunk and 4 saves into 3 records (LRU evicts the oldest)
    const std::vector<int32_t> P = make_prompt(61, 501, V);
    const std::vector<float> lp = m.prefill_split(P, 0, {13, 29, 30, 45}, {13, 29, 30, 45});
    const std::vector<float> lr = ref.prefill(P, 0);
    CHECK(same_bits(lp.data(), lr.data(), size_t(V)));
    CHECK(state_equal(m, 0, ref, 0, 61));
    CHECK(m.prefix_checkpoint_positions(0) == (std::vector<int64_t>{29, 30, 45}));
    CHECK(m.prefix_checkpoint_stats().saves == 4 && m.prefix_checkpoint_stats().evictions == 1);
    CHECK(m.prefix_checkpoint_positions(1).empty());   // per-slot records
    // a bad plan throws before any forward
    {
        const int64_t before = m.pos(1);
        CHECK_THROWS(m.prefill_split(P, 1, {13}, {12}));      // 12: not a forward boundary
        CHECK_THROWS(m.prefill_split(P, 1, {30, 13}, {}));    // unsorted
        CHECK_THROWS(m.prefill_split(P, 1, {61}, {}));        // split at the end
        CHECK(m.pos(1) == before);
    }

    // (2) restore + tail == a fresh prefill of the same ids, bitwise; decode continues bitwise
    const int32_t t0 = argmax(lp.data(), V);
    greedy_tail(m, 0, t0, 5);   // the reply decoded into the slot (pos 66)
    CHECK(m.pos(0) == 66 && m.prefix_checkpoint_positions(0).size() == 3);
    {
        const int i = m.prefix_checkpoint_find(0, 40);   // deepest <= 40: the checkpoint at 30
        CHECK(i >= 0 && m.prefix_checkpoint_pos(0, i) == 30);
        m.prefix_checkpoint_restore(0, i);
        CHECK(m.pos(0) == 30);
        CHECK(m.prefix_checkpoint_positions(0) == (std::vector<int64_t>{29, 30}));   // 45 > 30: invalidated
        ref.reset(1);
        ref.prefill(head_ids(P, 30), 1);
        CHECK(state_equal(m, 0, ref, 1, 30));   // the restored state IS the prefill state at 30
        const std::vector<int32_t> Q = make_prompt(20, 502, V);
        const std::vector<float> lk = m.prefill(Q, 0);
        ref.reset(1);
        const std::vector<float> lf = ref.prefill(cat_ids(head_ids(P, 30), Q), 1);
        CHECK(same_bits(lk.data(), lf.data(), size_t(V)));
        CHECK(state_equal(m, 0, ref, 1, 50));
        const std::vector<float> dk = greedy_tail(m, 0, argmax(lk.data(), V), 4), df = greedy_tail(ref, 1, argmax(lf.data(), V), 4);
        CHECK(dk.size() == df.size() && same_bits(dk.data(), df.data(), dk.size()));
        // without the GDP restore (truncate only) the logits differ: the test sees a broken restore
        NemoModel bad(ws, model_dir(), p, small_cfg());
        bad.prefill(P, 0);
        greedy_tail(bad, 0, t0, 5);
        bad.truncate(0, 30);
        const std::vector<float> lbad = bad.prefill(Q, 0);
        CHECK(!same_bits(lbad.data(), lf.data(), size_t(V)));
    }

    // (3) the live log's template-tail case: the next prompt shares all but the last 2 tokens.
    //     The tail plan saves at the last forward boundary <= end - 8 (no split).
    {
        m.reset(0);
        CHECK(m.prefix_checkpoint_positions(0).empty());
        const std::vector<int32_t> A = make_prompt(70, 503, V);
        const CkptPrefillPlan pl = plan_checkpoint_prefill(0, 70, cfg.prefill_chunk, 1, {}, 8);
        CHECK(pl.splits.empty() && pl.saves == (std::vector<int64_t>{56}));
        const std::vector<float> la = m.prefill_split(A, 0, pl.splits, pl.saves);
        greedy_tail(m, 0, argmax(la.data(), V), 3);
        const std::vector<int32_t> B = cat_ids(head_ids(A, 68), make_prompt(5, 504, V));   // common = 68 = |A| - 2
        const int i = m.prefix_checkpoint_find(0, 68);
        CHECK(i >= 0 && m.prefix_checkpoint_pos(0, i) == 56);
        m.prefix_checkpoint_restore(0, i);
        const std::vector<float> lb = m.prefill(std::vector<int32_t>(B.begin() + 56, B.end()), 0);
        ref.reset(1);
        const std::vector<float> lbf = ref.prefill(B, 1);
        CHECK(same_bits(lb.data(), lbf.data(), size_t(V)));
        CHECK(state_equal(m, 0, ref, 1, int64_t(B.size())));
        std::printf("    common = |A| - 2 = 68: restored the tail checkpoint at 56, re-prefilled 17 of %zu tokens; logits + caches "
                    "bitwise == fresh prefill\n", B.size());
    }

    // (4) LRU + refresh + invalidation, per slot
    {
        m.reset(0);
        m.reset(1);
        const std::vector<int32_t> R = make_prompt(48, 505, V);
        m.prefill_split(R, 1, {10, 20, 30}, {10, 20, 30});
        CHECK(m.prefix_checkpoint_positions(1) == (std::vector<int64_t>{10, 20, 30}));
        m.prefix_checkpoint_touch(1, m.prefix_checkpoint_find(1, 10));   // 10 is now the most recently used
        m.truncate(1, 40);   // >= every checkpoint: nothing invalidated
        const NemoModel::PrefixCkptStats s0 = m.prefix_checkpoint_stats();
        m.prefill(make_prompt(4, 506, V), 1);   // pos 44
        CHECK(m.prefix_checkpoint_save(1) >= 0);
        CHECK(m.prefix_checkpoint_positions(1) == (std::vector<int64_t>{10, 30, 44}));   // 20 = LRU evicted
        CHECK(m.prefix_checkpoint_stats().evictions == s0.evictions + 1);
        // same position again: refresh, no copy
        const uint64_t saves = m.prefix_checkpoint_stats().saves;
        m.prefix_checkpoint_save(1);
        CHECK(m.prefix_checkpoint_stats().saves == saves && m.prefix_checkpoint_stats().refreshes == s0.refreshes + 1);
        // restore to 30, re-forward the same tokens: a save at 44 again is a fresh copy (44 was dropped)
        m.prefix_checkpoint_restore(1, m.prefix_checkpoint_find(1, 30));
        CHECK(m.prefix_checkpoint_positions(1) == (std::vector<int64_t>{10, 30}));
        m.truncate(1, 15);   // below 30: dropped; 10 stays
        CHECK(m.prefix_checkpoint_positions(1) == (std::vector<int64_t>{10}));
        CHECK(m.prefix_checkpoint_positions(0).empty());   // slot 0 untouched by slot 1's truncations
        m.reset(1);
        CHECK(m.prefix_checkpoint_positions(1).empty());
        CHECK(m.prefix_checkpoint_find(1, 1000) == -1);
        CHECK_THROWS(m.prefix_checkpoint_restore(1, 0));   // an invalid record
    }

    // (5) MTP rows: the record keeps its row count; mtp_truncate below it lowers the count, and a
    //     restore cuts the rows to min(current, recorded)
    if (m.has_mtp()) {
        m.reset(0);
        const std::vector<int32_t> M = make_prompt(24, 507, V);
        m.prefill(M, 0);
        const std::vector<float> h(size_t(p.dim) * 23, 0.25f);
        m.mtp_append(0, h.data(), M.data() + 1, 23);   // rows 0..22 (row r: hidden r, token r+1)
        CHECK(m.mtp_len(0) == 23);
        const int i = m.prefix_checkpoint_save(0);
        m.prefill(make_prompt(6, 508, V), 0);
        m.mtp_append(0, h.data(), M.data() + 1, 4);
        CHECK(m.mtp_len(0) == 27);
        m.prefix_checkpoint_restore(0, i);
        CHECK(m.pos(0) == 24 && m.mtp_len(0) == 23);
        m.mtp_truncate(0, 10);   // a rollback below the recorded count: the record follows
        m.prefill(make_prompt(3, 509, V), 0);
        m.prefix_checkpoint_restore(0, i);
        CHECK(m.pos(0) == 24 && m.mtp_len(0) == 10);
    }

    // (6) verify-scratch isolation: snapshot_gdp / forward_verify / rollback_verify never touch a
    //     checkpoint, and checkpoint save / restore never touch the verify scratch
    {
        m.reset(0);
        ref.reset(1);
        const std::vector<int32_t> S = make_prompt(24, 510, V);
        m.prefill(S, 0);
        const int i = m.prefix_checkpoint_save(0);   // state at 24
        m.snapshot_gdp(0);                            // scratch = state at 24 too
        const std::vector<int32_t> d = make_prompt(3, 511, V);
        std::vector<float> la, ha;
        m.forward_verify(d.data(), 3, 0, &la, &ha);
        m.rollback_verify(0, 1);                      // restore_gdp + replay 1: pos 25
        CHECK(m.pos(0) == 25 && m.prefix_checkpoint_pos(0, i) == 24);
        greedy_tail(m, 0, d[1], 3);
        m.prefix_checkpoint_restore(0, i);
        ref.prefill(S, 1);
        CHECK(state_equal(m, 0, ref, 1, 24));         // the checkpoint survived the spec verify
        // the other way round: scratch taken at Y, checkpoint traffic, restore_gdp == Y
        m.prefill(make_prompt(5, 512, V), 0);         // pos 29
        m.snapshot_gdp(0);
        const std::vector<uint8_t> y = gdp_copy(m, 0);
        m.prefix_checkpoint_save(0);                  // 29
        m.prefill(make_prompt(7, 513, V), 0);
        m.prefix_checkpoint_save(0);                  // 36 (may evict)
        m.prefix_checkpoint_restore(0, m.prefix_checkpoint_find(0, 24));
        m.restore_gdp(0);
        CHECK(gdp_copy(m, 0) == y);
    }

    // (7) the planner
    {
        const CkptPrefillPlan a = plan_checkpoint_prefill(0, 100, 64, 1, {70, 30, 30, 0, 100, 120}, 0);
        CHECK(a.splits == (std::vector<int64_t>{30, 70}) && a.saves == (std::vector<int64_t>{30, 70}));
        // Metal-like min piece 16: a split that would leave < 16 tokens snaps to the chunk grid
        const CkptPrefillPlan b = plan_checkpoint_prefill(0, 200, 64, 16, {70, 75, 140}, 8);
        CHECK(b.splits == (std::vector<int64_t>{64, 128}) && b.saves == (std::vector<int64_t>{64, 128, 192}));
        // hints below the reuse point are dropped; == r0 is a save before the first forward
        const CkptPrefillPlan c = plan_checkpoint_prefill(50, 120, 64, 1, {10, 50, 80}, 8);
        CHECK(c.splits == (std::vector<int64_t>{80}) && c.saves == (std::vector<int64_t>{50, 80}));
        // the tail save sits on the last segment's grid, never splits
        const CkptPrefillPlan d = plan_checkpoint_prefill(0, 150, 64, 1, {20}, 8);
        CHECK(d.splits == (std::vector<int64_t>{20}) && d.saves == (std::vector<int64_t>{20, 84}));
        const CkptPrefillPlan e = plan_checkpoint_prefill(0, 5, 64, 1, {}, 8);   // too short for a tail save
        CHECK(e.splits.empty() && e.saves.empty());
        const CkptPrefillPlan f = plan_checkpoint_prefill(40, 45, 64, 1, {}, 2);  // tail = r0 (before the forward)
        CHECK(f.splits.empty() && f.saves == (std::vector<int64_t>{40}));
        // min piece 16, the last piece: a split at 600 of a 610-token prompt would leave a 10-token
        // forward (another route than the unsplit 34-token last chunk): dropped, save on the grid
        const CkptPrefillPlan h1 = plan_checkpoint_prefill(0, 610, 64, 16, {600}, 8);
        CHECK(h1.splits.empty() && h1.saves == (std::vector<int64_t>{576}));
        // 96 tokens, chunk 32 (last chunk full): 50 then 90 -> 82 leaves 14 at the end -> drop 82;
        // then 50 leaves 32 + 14 -> drop 50; saves fall onto the grid {32, 64}
        const CkptPrefillPlan h2 = plan_checkpoint_prefill(0, 96, 32, 16, {50, 90}, 8);
        CHECK(h2.splits.empty() && h2.saves == (std::vector<int64_t>{32, 64}));
        // a short unsplit remainder (200 % 64 = 8) must stay exactly that: only grid splits
        const CkptPrefillPlan h3 = plan_checkpoint_prefill(0, 200, 64, 16, {100}, 0);
        CHECK(h3.splits.empty() && h3.saves == (std::vector<int64_t>{64}));
        // legal: pieces 18 + 25 + 21 (all >= 16, last chunk of the unsplit prefill is full)
        const CkptPrefillPlan h4 = plan_checkpoint_prefill(0, 96, 32, 16, {50, 75}, 8);
        CHECK(h4.splits == (std::vector<int64_t>{50, 75}) && h4.saves == (std::vector<int64_t>{50, 75}));
        // the fix-up never re-snaps a save to position 0
        const CkptPrefillPlan h5 = plan_checkpoint_prefill(0, 40, 32, 16, {20}, 0);
        CHECK(h5.splits.empty() && h5.saves.empty());
        // every plan is legal for prefill_split: saves on forward boundaries, bitwise == prefill
        m.reset(0);
        ref.reset(1);
        const std::vector<int32_t> T = make_prompt(83, 514, V);
        const CkptPrefillPlan g = plan_checkpoint_prefill(0, 83, cfg.prefill_chunk, 3, {5, 17, 18, 41, 77}, 8);
        const std::vector<float> lg = m.prefill_split(T, 0, g.splits, g.saves);
        const std::vector<float> lt = ref.prefill(T, 1);
        CHECK(same_bits(lg.data(), lt.data(), size_t(V)) && state_equal(m, 0, ref, 1, 83));
        std::printf("    plan(0, 83, chunk 8, min piece 3, hints 5/17/18/41/77, tail 8): splits %zu, saves %zu; "
                    "logits + caches bitwise == prefill\n", g.splits.size(), g.saves.size());
    }
    const NemoModel::PrefixCkptStats& st = m.prefix_checkpoint_stats();
    std::printf("    checkpoint stats: saves %llu, refreshes %llu, restores %llu, evictions %llu, invalidated %llu; "
                "%.2f KB GDP per checkpoint (synthetic dims)\n",
                (unsigned long long)st.saves, (unsigned long long)st.refreshes, (unsigned long long)st.restores,
                (unsigned long long)st.evictions, (unsigned long long)st.invalidated, double(m.gdp_state().slot_stride()) / 1024.0);
}

// perf2-ckpt-auto: prefix checkpoints under --spec auto (tests/auto_ckpt_check.hpp) on the default
// and the checkpoint-shaped MTP head: planned auto prefill == unplanned, path k (restore + planned
// resume) == a fresh start (greedy / sampled, twice, after drafted decodes), path b after path k,
// plain records never resumed, an interrupt inside the resumed prefill, the plan contract.
static void test_auto_prefix_ckpt() {
    for (const std::string& dir : {model_dir(), mtpreal_dir()}) {
        WeightStore ws(dir);
        const ModelParams p = ModelParams::load(dir + "/params.json");
        const int V = p.vocab_size;
        StopAtObserver stop;
        EngineConfig c = small_cfg();   // 2 slots, chunk 8
        c.gdp_prefix_bank = true;
        c.prefix_checkpoints = 4;
        c.observer = &stop;
        NemoModel m(ws, dir, p, c);
        CHECK(m.has_mtp() && m.prefix_snapshots() && m.prefix_checkpoint_capacity() == 4);
        // GDP store: 2 live + 2 scratch + 2 x 4 checkpoints + 2 prefix-bank slots
        CHECK(m.gdp_state().n_slots() == 2 * 2 + 2 * 4 + 2);
        std::printf("    [%s]\n", dir == model_dir() ? "default MTP head" : "checkpoint-shaped MTP head");
        AutoCkptSpec sp;
        sp.p1 = make_prompt(61, 81, V);
        sp.hints = {20, 37};
        sp.c2 = 45;
        sp.t2 = make_prompt(20, 82, V);
        sp.hints2 = {37, 50};
        sp.c3 = 30;
        sp.t3 = make_prompt(15, 83, V);
        sp.xb = make_prompt(9, 84, V);
        CHECK(auto_ckpt_matches_fresh(m, sp, &stop));
    }
}

// =====================================================================================
// block prefill (EngineConfig::prefill_block): layer-major over many chunks, one expert pass
// =====================================================================================
static std::vector<int> block_rows(const std::vector<TokenRange>& fw, const std::vector<int64_t>& stops, int block, int min_rows) {
    std::vector<int> v;
    size_t next = 0;
    for (const PrefillStep& st : group_prefill_blocks(fw, stops, block, min_rows)) {
        CHECK(st.first == next && st.count > 0);   // every chunk once, in order
        next = st.first + st.count;
        v.push_back(int(fw[next - 1].end - fw[st.first].begin));
    }
    CHECK(next == fw.size());
    return v;
}
static void test_prefill_block_plan() {
    using V = std::vector<int>;
    const int C = 64;
    auto fw = [&](int64_t b, int64_t n) { return chunk_ranges(b, n, C); };
    CHECK(block_rows(fw(0, 200), {}, 0, 256) == (V{64, 64, 64, 8}));         // off
    CHECK(block_rows(fw(0, 255), {}, 2048, 256) == (V{64, 64, 64, 63}));     // short prompt: as before
    CHECK(block_rows(fw(0, 256), {}, 2048, 256) == (V{256}));
    CHECK(block_rows(fw(0, 5000), {}, 2048, 256) == (V{2048, 2048, 904}));
    CHECK(block_rows(fw(0, 4096 + 100), {}, 2048, 256) == (V{2048, 1024, 1124}));
    CHECK(block_rows(fw(0, 8192), {}, 2048, 256) == (V{2048, 2048, 2048, 1024, 1024}));
    CHECK(block_rows(fw(0, 8192), {4096}, 2048, 256) == (V{2048, 2048, 2048, 1024, 1024}));
    CHECK(block_rows(fw(0, 8192), {}, 1024, 256) == V(8, 1024));
    CHECK(block_rows(fw(0, 2048), {}, 2048, 256) == (V{2048}));
    CHECK(block_rows(fw(0, 3327), {}, 2048, 256) == (V{2048, 1279}));
    CHECK(block_rows(fw(700, 300), {}, 2048, 256) == (V{300}));              // resumed prompt
    CHECK(block_rows(fw(0, 1000), {}, 100, 256) == (V{64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 40}));   // block < 2 chunks
    // a checkpoint save is a hard boundary
    std::vector<TokenRange> cut = fw(0, 1000);
    const std::vector<TokenRange> rest = fw(1000, 500);
    cut.insert(cut.end(), rest.begin(), rest.end());
    CHECK(block_rows(cut, {1000}, 2048, 256) == (V{1000, 500}));
    CHECK(block_rows(cut, {}, 2048, 256) == (V{1500}));                      // a split without a save is not
    CHECK(block_rows(fw(0, 320), {256}, 2048, 256) == (V{256, 64}));
}

static void test_prefill_block() {
    for (const std::string& dir : {model_dir(), shared_dir()}) {
        WeightStore ws(dir);
        const ModelParams p = ModelParams::load(dir + "/params.json");
        const int V = p.vocab_size;
        const std::vector<int32_t> P = make_prompt(150, 777, V);
        EngineConfig base = small_cfg();   // chunk 8, 40 slots
        base.prefix_checkpoints = 3;
        NemoModel ref(ws, dir, p, base);
        const std::vector<float> lr = ref.prefill(P, 0);
        struct Case { int block, min_rows; uint64_t slots; int io; bool prefetch; };
        for (const Case& z : {Case{32, 16, 40, 0, true}, Case{64, 16, 40, 3, true}, Case{512, 16, 40, 0, false},
                              Case{64, 16, 7, 2, true}, Case{64, 16, 300, 0, true}}) {
            EngineConfig c = base;
            c.prefill_block = z.block;
            c.prefill_block_min = z.min_rows;
            c.arena_budget = z.slots * 16384;
            c.io_threads = z.io;
            c.prefetch = z.prefetch;
            WaveLog log;
            c.observer = &log;
            NemoModel m(ws, dir, p, c);
            const std::vector<float> lb = m.prefill(P, 0);
            CHECK(same_bits(lb.data(), lr.data(), size_t(V)));
            CHECK(state_equal(m, 0, ref, 0, 150));
            int widest = 0;
            for (const MoeWaveInfo& w : log.w) widest = std::max(widest, w.n);
            CHECK(widest == std::min(z.block, 150));   // blocks really ran, none past the limit
            // split plan: saves inside, then a restore resumes bitwise
            m.reset(0);
            const std::vector<float> ls = m.prefill_split(P, 0, {61, 100}, {61, 100});
            CHECK(same_bits(ls.data(), lr.data(), size_t(V)) && state_equal(m, 0, ref, 0, 150));
            CHECK(m.prefix_checkpoint_positions(0) == (std::vector<int64_t>{61, 100}));
            m.prefix_checkpoint_restore(0, m.prefix_checkpoint_find(0, 61));
            const std::vector<float> lt = m.prefill(std::vector<int32_t>(P.begin() + 61, P.end()), 0);
            CHECK(same_bits(lt.data(), lr.data(), size_t(V)) && state_equal(m, 0, ref, 0, 150));
            // decode continues bitwise
            NemoModel r2(ws, dir, p, base);
            std::vector<float> a = lb, b = r2.prefill(P, 0);
            for (int i = 0; i < 4; ++i) {
                const int32_t t = argmax(b.data(), V);
                a = m.decode_step(0, t);
                b = r2.decode_step(0, t);
                CHECK(same_bits(a.data(), b.data(), size_t(V)));
            }
            m.arena().wait_idle();
            CHECK(m.arena().check_invariants().empty() && m.arena().pinned_slots() == 0 && m.arena().stats().io_errors == 0);
        }
    }
    // the point of it: far fewer expert reads for the same prompt at the same arena
    {
        WeightStore ws(model_dir());
        const ModelParams p = ModelParams::load(model_dir() + "/params.json");
        const std::vector<int32_t> P = make_prompt(200, 778, p.vocab_size);
        auto reads = [&](int block) {
            EngineConfig c = small_cfg();
            c.arena_budget = 200ull * 16384;
            c.prefill_block = block;
            c.prefill_block_min = 16;
            NemoModel m(ws, model_dir(), p, c);
            m.prefill(P, 0);
            return m.arena().stats().bytes_read;
        };
        const uint64_t r0 = reads(0), r1 = reads(200);
        CHECK(r1 * 4 < r0);
        std::printf("    200-token prompt, 200 of 464 experts resident: %.1f MB read in chunks of 8, %.1f MB as one block\n",
                    double(r0) / 1e6, double(r1) / 1e6);
    }
    // MTP sessions and embedding overrides take the block path too
    {
        WeightStore ws(model_dir());
        const ModelParams p = ModelParams::load(model_dir() + "/params.json");
        const std::vector<int32_t> P = make_prompt(90, 779, p.vocab_size);
        EngineConfig c = small_cfg(), cb = small_cfg();
        cb.prefill_block = 48;
        cb.prefill_block_min = 16;
        NemoModel m0(ws, model_dir(), p, c), m1(ws, model_dir(), p, cb);
        const SamplerParams greedy{0.f, 1.f, 0.f};
        auto run = [&](NemoModel& m) {
            Sampler smp(greedy, 1);
            MtpSession s(m, 0, greedy, 7);
            const std::vector<int32_t> seq = s.start(P, smp);
            return std::make_pair(seq, m.mtp_len(0));
        };
        CHECK(run(m0) == run(m1) && state_equal(m0, 0, m1, 0, 90));
        const KVView x = m0.mtp_kv().view(0, 0, {0, 89}), y = m1.mtp_kv().view(0, 0, {0, 89});
        CHECK(!std::memcmp(x.k, y.k, 89 * x.row_bytes) && !std::memcmp(x.v, y.v, 89 * x.row_bytes));
        // --spec auto: same prefill, and a stop inside the prompt lands on the end of the block with
        // every MTP row of it appended, so the session resumes from there bitwise
        {
            StopAtObserver stop;
            EngineConfig cs = cb;
            cs.observer = &stop;
            NemoModel m2(ws, model_dir(), p, cs);
            auto start = [&](NemoModel& m, size_t reuse) {
                Sampler smp(greedy, 1);
                AutoSession s(m, 0, greedy, 7, 8);
                return s.start(P, smp, reuse);
            };
            auto mtp_same = [&](NemoModel& m) {
                const KVView a = m0.mtp_kv().view(0, 0, {0, 89}), b = m.mtp_kv().view(0, 0, {0, 89});
                return m0.mtp_len(0) == 89 && m.mtp_len(0) == 89 && !std::memcmp(a.k, b.k, 89 * a.row_bytes) &&
                       !std::memcmp(a.v, b.v, 89 * a.row_bytes) && m0.last_hidden(0) == m.last_hidden(0);
            };
            m0.reset(0);
            const std::vector<int32_t> s0 = start(m0, 0);
            CHECK(start(m2, 0) == s0 && state_equal(m0, 0, m2, 0, 90) && mtp_same(m2));
            m2.reset(0);
            stop.at = 10;
            bool threw = false;
            try {
                start(m2, 0);
            } catch (const std::runtime_error&) { threw = true; }
            CHECK(threw && m2.pos(0) == 48 && m2.mtp_len(0) >= 47);
            CHECK(start(m2, 48) == s0 && state_equal(m0, 0, m2, 0, 90) && mtp_same(m2));
        }
        std::vector<std::vector<float>> rows(P.size(), std::vector<float>(size_t(p.dim), 0.25f));
        std::vector<const float*> emb;
        for (size_t i = 0; i < P.size(); ++i) emb.push_back(i % 3 == 1 ? rows[i].data() : nullptr);
        m0.reset(0);
        m1.reset(0);
        const std::vector<float> e0 = m0.prefill(P, 0, emb), e1 = m1.prefill(P, 0, emb);
        CHECK(same_bits(e0.data(), e1.data(), e0.size()));
    }
    // a negative block size is refused at construction
    CHECK_THROWS([] {
        WeightStore ws(model_dir());
        EngineConfig c = small_cfg();
        c.prefill_block = -1;
        NemoModel m(ws, model_dir(), ModelParams::load(model_dir() + "/params.json"), c);
    }());
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: test_orchestrator <scratch dir>\n"); return 2; }
    g_dir = argv[1];
    for (const std::string& d : {g_dir, model_dir(), shared_dir()}) mkdir(d.c_str(), 0755);
    synth::MiniDims dims;
    const size_t nt = synth::write_synth_model(model_dir(), dims, 1234);
    synth::MiniDims shd = dims;
    shd.sharing = sharing_string();
    synth::write_synth_model(shared_dir(), shd, 1234);
    synth::MiniDims mrd = dims;
    mrd.mtp_real = true;
    mkdir(mtpreal_dir().c_str(), 0755);
    synth::write_synth_model(mtpreal_dir(), mrd, 1234);
    synth::write_synth_tekken(tekken_path());
    synth::MiniDims vd = dims;   // + a 2-layer vision tower (hidden 64, 4 heads x 16, ffn 128), text model unchanged
    vd.vis_layers = 2;
    mkdir(vision_dir().c_str(), 0755);
    synth::write_synth_model(vision_dir(), vd, 1234);
    struct stat sb {}, se {};
    stat((model_dir() + "/dense.bin").c_str(), &sb);
    stat((model_dir() + "/experts.bin").c_str(), &se);
    std::printf("synthetic mini-model: %zu tensors, dense.bin %lld B, experts.bin %lld B (dim 64, vocab 2048, 72 sublayers)\n",
                nt, (long long)sb.st_size, (long long)se.st_size);

    const std::vector<std::pair<const char*, std::function<void()>>> tests = {
        {"schedule: fork pattern parse (72 sublayers -> 40 blocks)", test_pattern_parse},
        {"schedule: manifest presence == hybrid_layer_pattern", test_schedule_manifest},
        {"schedule: dsa.sharing indexer reuse", test_schedule_sharing},
        {"KV accounting: 8 DSA layers vs design-notes ladder", test_kv_accounting},
        {"end-to-end prefill + decode (synthetic mini-model)", test_end_to_end},
        {"greedy decode == golden from reference components", test_golden},
        {"golden with dsa.sharing reuse", test_golden_shared},
        {"arena: prefetch(N+1) before fetch(N+1), async IO", test_arena_pipelining},
        {"selective prefill prefetch (votes / top-B / first-MoE): IO only", test_prefetch_select},
        {"vote-ordered prefetch read budget (prefetch_budget): IO only", test_prefetch_budget},
        {"arena warm-start: save/restore, bitwise logits, corrupt/missing fallback", test_arena_warmstart},
        {"arena budget clamp: avail - planned - reserve, floor 8 GiB", test_arena_budget_clamp},
        {"sampler + MTP: determinism, greedy == golden, rollback", test_mtp},
        {"prefix checkpoints: split prefill, restore + tail bitwise, LRU", test_prefix_checkpoints},
        {"block prefill: grouping plan (stops, short prompts, remainder)", test_prefill_block_plan},
        {"block prefill == chunked prefill BITWISE; fewer expert reads", test_prefill_block},
        {"MTP chaining contract: megatron + shortcut head vs reference", test_mtp_contract},
        {"spec decode: prompt lookup drafting + shared verify target", test_lookup},
        {"adaptive spec: auto lookup/mtp/plain gating + greedy identity", test_auto},
        {"MTP gate: legacy equivalence, synthetic open/close/cooldown, calibration", test_spec_gate},
        {"RowPool: persistent verify-row helpers, exceptions, bitwise, timing", test_row_pool},
        {"adaptive spec: prefix resume (paths a/b) == fresh prefill", test_auto_resume},
        {"adaptive spec: prefix checkpoints (path k) == fresh prefill", test_auto_prefix_ckpt},
        {"chat template (Mistral v5 / tekken v15)", test_chat_template},
        {"chat -> tokens -> prefill -> sampled decode", test_chat_to_decode},
        {"params/manifest contract errors", test_contracts},
        {"vision: preprocessing (PIL blend, cv2 cubic, normalize, patches)", test_vision_preprocess},
        {"vision: params parsing, unsupported configs explained", test_vision_params},
        {"vision: tower on CPU vs f64 oracle, thread/chunk invariance", test_vision_encoder_cpu},
        {"vision: [IMG] embedding overrides in prefill, lazy tower", test_vision_prefill},
    };
    int passed = 0;
    for (const auto& [name, fn] : tests) {
        const int before = g_failed;
        const auto t0 = std::chrono::steady_clock::now();
        try {
            fn();
        } catch (const std::exception& e) {
            ++g_failed;
            std::fprintf(stderr, "    EXCEPTION: %s\n", e.what());
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const bool ok = g_failed == before;
        passed += ok;
        std::printf("[%s] %-58s %9.1f ms\n", ok ? "PASS" : "FAIL", name, ms);
        std::fflush(stdout);
    }
    std::printf("%d/%zu tests passed, %d checks, %d failed\n", passed, tests.size(), g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
