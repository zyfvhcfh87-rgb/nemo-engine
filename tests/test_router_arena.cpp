// Tests for src/core/router.* and src/core/arena.*. Synthetic data only: the
// router golden file comes from tests/router_oracle.py (std-only Python); the
// arena reads a few-hundred-KB synthetic "experts.bin" written into build/.
//
// usage: test_router_arena <router_golden.txt> <synthetic experts file to create>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "core/arena.hpp"
#include "core/router.hpp"
#include "../tools/arena_trace_replay.hpp"

using namespace nemo;
using router::Selection;

static int g_fail = 0, g_checks = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(c)) {                                                               \
            ++g_fail;                                                             \
            std::fprintf(stderr, "  FAIL %s:%d  %s\n", __FILE__, __LINE__, #c);   \
        }                                                                         \
    } while (0)

static int g_tests = 0, g_tests_failed = 0;
template <class F>
static void run(const char* name, F fn) {
    int f0 = g_fail;
    auto t0 = std::chrono::steady_clock::now();
    fn();
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++g_tests;
    bool ok = g_fail == f0;
    if (!ok) ++g_tests_failed;
    std::printf("[%s] %-58s %8.2f ms\n", ok ? "PASS" : "FAIL", name, ms);
}

static std::string g_golden, g_synth;

// =============================== router =========================================

// Independent brute-force reference (double precision, full sort).
static void brute_force(const std::vector<float>& logits, const std::vector<float>& bias, int k,
                        std::vector<int>* ids, std::vector<double>* w, std::vector<double>* sel_out) {
    size_t n = logits.size();
    std::vector<double> s(n), sel(n);
    for (size_t i = 0; i < n; ++i) {
        s[i] = 1.0 / (1.0 + std::exp(-static_cast<double>(logits[i])));
        sel[i] = s[i] + (bias.empty() ? 0.0 : bias[i]);
    }
    std::vector<int> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = static_cast<int>(i);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return sel[a] != sel[b] ? sel[a] > sel[b] : a < b; });
    ids->assign(order.begin(), order.begin() + std::min<size_t>(k, n));
    double d = 0;
    for (int i : *ids) d += s[i];
    w->clear();
    for (int i : *ids) w->push_back(s[i] / d);
    if (sel_out) *sel_out = sel;
}

static double wsum(const Selection& s) {
    double t = 0;
    for (auto& p : s) t += p.second;
    return t;
}

static void put_bf16(std::vector<uint8_t>& b, uint16_t h) { b.push_back(h & 0xFF); b.push_back(h >> 8); }
static void put_f32(std::vector<uint8_t>& b, float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    for (int i = 0; i < 4; ++i) b.push_back((u >> (8 * i)) & 0xFF);
}

struct GoldenCase {
    std::string name, mode;
    int n = 0, k = 0, dim = 0;
    double tol = 0, margin = 0;
    std::vector<uint8_t> logits, gate, bias;  // raw little-endian bytes
    std::vector<float> x;
    std::vector<int> ids;
    std::vector<double> w;
};

static bool kv(const std::string& tok, const char* key, std::string* v) {
    size_t L = std::strlen(key);
    if (tok.compare(0, L, key) != 0 || tok.size() <= L || tok[L] != '=') return false;
    *v = tok.substr(L + 1);
    return true;
}

static std::vector<GoldenCase> load_golden(const std::string& path) {
    std::vector<GoldenCase> out;
    std::ifstream f(path);
    if (!f) return out;
    std::string tok;
    while (f >> tok) {
        if (tok != "case") continue;
        GoldenCase c;
        f >> c.name;
        for (int i = 0; i < 6; ++i) {
            f >> tok;
            std::string v;
            if (kv(tok, "mode", &v)) c.mode = v;
            else if (kv(tok, "n", &v)) c.n = std::stoi(v);
            else if (kv(tok, "k", &v)) c.k = std::stoi(v);
            else if (kv(tok, "dim", &v)) c.dim = std::stoi(v);
            else if (kv(tok, "tol", &v)) c.tol = std::stod(v);
            else if (kv(tok, "margin", &v)) c.margin = v == "inf" ? INFINITY : std::stod(v);
        }
        while (f >> tok && tok != "end") {
            if (tok == "logits" || tok == "gate") {
                size_t cnt = tok == "logits" ? c.n : static_cast<size_t>(c.n) * c.dim;
                auto& dst = tok == "logits" ? c.logits : c.gate;
                dst.reserve(cnt * 2);
                for (size_t i = 0; i < cnt; ++i) { std::string h; f >> h; put_bf16(dst, static_cast<uint16_t>(std::stoul(h, nullptr, 16))); }
            } else if (tok == "x") {
                for (int i = 0; i < c.dim; ++i) {
                    std::string h; f >> h; uint32_t u = static_cast<uint32_t>(std::stoul(h, nullptr, 16));
                    float v; std::memcpy(&v, &u, 4); c.x.push_back(v);
                }
            } else if (tok == "bias") {
                for (int i = 0; i < c.n; ++i) {
                    std::string h; f >> h; uint32_t u = static_cast<uint32_t>(std::stoul(h, nullptr, 16));
                    for (int b = 0; b < 4; ++b) c.bias.push_back((u >> (8 * b)) & 0xFF);
                }
            } else if (tok == "ids") {
                for (int i = 0; i < c.k; ++i) { int v; f >> v; c.ids.push_back(v); }
            } else if (tok == "w") {
                for (int i = 0; i < c.k; ++i) { double v; f >> v; c.w.push_back(v); }
            }
        }
        out.push_back(std::move(c));
    }
    return out;
}

static void test_bf16_helpers() {
    using router::bf16_to_f32;
    using router::f32_to_bf16;
    CHECK(bf16_to_f32(0x3F80) == 1.0f);
    CHECK(bf16_to_f32(0xC000) == -2.0f);
    CHECK(bf16_to_f32(0x0000) == 0.0f);
    CHECK(std::isinf(bf16_to_f32(0x7F80)));
    CHECK(std::isnan(bf16_to_f32(0x7FC0)));
    // round-to-nearest-even at the exact halfway point
    float h1, h2, up;
    uint32_t u1 = 0x3F808000u, u2 = 0x3F818000u, u3 = 0x3F808001u;
    std::memcpy(&h1, &u1, 4); std::memcpy(&h2, &u2, 4); std::memcpy(&up, &u3, 4);
    CHECK(f32_to_bf16(h1) == 0x3F80);  // tie -> even (down)
    CHECK(f32_to_bf16(h2) == 0x3F82);  // tie -> even (up)
    CHECK(f32_to_bf16(up) == 0x3F81);  // above half -> up
    CHECK(f32_to_bf16(1.0f) == 0x3F80);
    CHECK(f32_to_bf16(NAN) & 0x0040);
    // every bf16 round-trips exactly through f32
    int bad = 0;
    for (uint32_t h = 0; h < 0x10000; ++h) {
        float f = bf16_to_f32(static_cast<uint16_t>(h));
        if (!std::isnan(f) && f32_to_bf16(f) != h) ++bad;
    }
    CHECK(bad == 0);
    // unaligned little-endian loads
    uint8_t buf[9] = {0xAA, 0x80, 0x3F, 0x00, 0x00, 0x80, 0x3F, 0, 0};
    CHECK(router::load_bf16(buf + 1) == 1.0f);
    CHECK(router::load_f32(buf + 3) == 1.0f);
}

static void test_golden_replay() {
    auto cases = load_golden(g_golden);
    CHECK(cases.size() == 9);
    for (const auto& c : cases) {
        Selection got;
        if (c.mode == "logits") {
            CHECK(c.logits.size() == static_cast<size_t>(c.n) * 2);
            got = router::select_experts(c.logits.data(), c.bias.data(), c.n, c.k);
        } else {
            CHECK(c.gate.size() == static_cast<size_t>(c.n) * c.dim * 2);
            router::RouterParams p;
            p.n_experts = c.n;
            p.top_k = c.k;
            auto r = router::route(c.gate.data(), c.x.data(), c.dim, c.bias.data(), p);
            got = r.experts;
            CHECK(r.routed_scale == 3.16f);
            CHECK(r.shared_weight == 1.0f);
        }
        bool ids_ok = got.size() == c.ids.size();
        double max_err = 0;
        for (size_t i = 0; ids_ok && i < got.size(); ++i) {
            ids_ok = got[i].first == c.ids[i];
            max_err = std::max(max_err, std::fabs(got[i].second - c.w[i]));
        }
        CHECK(ids_ok);
        CHECK(max_err <= c.tol);
        CHECK(std::fabs(wsum(got) - 1.0) < 1e-5);
        std::printf("       %-26s k=%-3d ids %s  max|dw|=%.2e (tol %.0e)  margin=%.2e\n", c.name.c_str(), c.k,
                    ids_ok ? "==" : "!=", max_err, c.tol, c.margin);
    }
}

static void test_brute_force() {
    std::mt19937 rng(1234);
    std::normal_distribution<float> lg(0.0f, 2.0f), bs(0.0f, 0.05f);
    int bad_set = 0, bad_order = 0, bad_sum = 0, trials = 300;
    for (int t = 0; t < trials; ++t) {
        int n = (t % 3 == 0) ? 64 : 512;
        int k = 1 + t % 16;
        std::vector<float> logits(n), bias(n);
        for (auto& v : logits) v = router::bf16_to_f32(router::f32_to_bf16(lg(rng)));
        for (auto& v : bias) v = bs(rng);
        Selection s = router::select_experts_f32(logits.data(), bias.data(), n, k);
        std::vector<int> ref_ids;
        std::vector<double> ref_w, sel;
        brute_force(logits, bias, k, &ref_ids, &ref_w, &sel);
        // set property: every selected biased score >= every unselected one
        // (within f32 rounding of the score), plus unique ids and count k.
        std::set<int> chosen;
        for (auto& p : s) chosen.insert(p.first);
        double min_in = 1e9, max_out = -1e9;
        for (int i = 0; i < n; ++i) {
            if (chosen.count(i)) min_in = std::min(min_in, sel[i]);
            else max_out = std::max(max_out, sel[i]);
        }
        if (chosen.size() != static_cast<size_t>(k) || min_in < max_out - 1e-6) ++bad_set;
        for (size_t j = 1; j < s.size(); ++j)
            if (sel[s[j].first] > sel[s[j - 1].first] + 1e-6) ++bad_order;
        if (std::fabs(wsum(s) - 1.0) > 1e-5) ++bad_sum;
    }
    CHECK(bad_set == 0);
    CHECK(bad_order == 0);
    CHECK(bad_sum == 0);
    std::printf("       %d random rows (n=64/512, k=1..16): set/order/sum violations %d/%d/%d\n", trials, bad_set,
                bad_order, bad_sum);
}

static void test_bias_in_score_space() {
    // Two experts: A logit 0.0 (s=0.5), B logit 0.2 (s=0.5498). Bias A=+0.1.
    //   score space: sel_A = 0.6     > sel_B = 0.5498  -> A wins
    //   logit space: sel_A = s(0.1)=0.525 < 0.5498     -> B wins
    float logits[2] = {0.0f, 0.2f}, bias[2] = {0.1f, 0.0f};
    auto s = router::select_experts_f32(logits, bias, 2, 1, router::BiasSpace::Score);
    CHECK(s.size() == 1 && s[0].first == 0 && s[0].second == 1.0f);
    auto l = router::select_experts_f32(logits, bias, 2, 1, router::BiasSpace::Logit);
    CHECK(l.size() == 1 && l[0].first == 1);
    // k=2: the weights use the UNBIASED sigmoid, not s+b
    auto s2 = router::select_experts_f32(logits, bias, 2, 2);
    double sa = 0.5, sb = 1.0 / (1.0 + std::exp(-0.2));
    CHECK(s2[0].first == 0 && s2[1].first == 1);
    CHECK(std::fabs(s2[0].second - sa / (sa + sb)) < 1e-6);
    CHECK(std::fabs(s2[1].second - sb / (sa + sb)) < 1e-6);
    // A negative bias can push the top expert out entirely.
    float bias3[2] = {0.0f, -1.0f};
    auto s3 = router::select_experts_f32(logits, bias3, 2, 1);
    CHECK(s3[0].first == 0);
    // Raw-byte entry point agrees with the f32 one.
    std::vector<uint8_t> lb, bb;
    for (float v : logits) put_bf16(lb, router::f32_to_bf16(v));
    for (float v : bias) put_f32(bb, v);
    auto r = router::select_experts(lb.data(), bb.data(), 2, 1);
    CHECK(r.size() == 1 && r[0].first == 0);
}

static void test_determinism_and_edges() {
    std::mt19937 rng(99);
    std::uniform_int_distribution<int> coarse(0, 2);
    std::vector<float> logits(512), bias(512, 0.0f);
    for (auto& v : logits) v = static_cast<float>(coarse(rng));  // massive ties
    auto a = router::select_experts_f32(logits.data(), bias.data(), 512, 10);
    bool same = true;
    for (int rep = 0; rep < 20; ++rep) {
        auto b = router::select_experts_f32(logits.data(), bias.data(), 512, 10);
        same = same && b.size() == a.size() &&
               std::equal(a.begin(), a.end(), b.begin(), [](auto& x, auto& y) {
                   return x.first == y.first && std::memcmp(&x.second, &y.second, 4) == 0;
               });
    }
    CHECK(same);
    // ties -> ascending id among equal top scores
    std::vector<int> twos;
    for (int i = 0; i < 512; ++i) if (logits[i] == 2.0f) twos.push_back(i);
    bool tie_ok = twos.size() >= 10;
    for (int i = 0; tie_ok && i < 10; ++i) tie_ok = a[i].first == twos[i];
    CHECK(tie_ok);
    // all-equal logits -> experts 0..9, uniform weights
    std::vector<float> zeros(512, 0.0f);
    auto z = router::select_experts_f32(zeros.data(), nullptr, 512, 10);
    bool uni = z.size() == 10;
    for (int i = 0; uni && i < 10; ++i) uni = z[i].first == i && std::fabs(z[i].second - 0.1f) < 1e-7f;
    CHECK(uni);
    // edges: k=0, k>n, n=0, null biases, NaN logit never selected over finite ones
    CHECK(router::select_experts_f32(zeros.data(), nullptr, 512, 0).empty());
    CHECK(router::select_experts_f32(zeros.data(), nullptr, 0, 10).empty());
    auto all = router::select_experts_f32(zeros.data(), nullptr, 4, 10);
    CHECK(all.size() == 4 && std::fabs(wsum(all) - 1.0) < 1e-6);
    float withnan[4] = {NAN, -3.0f, -2.0f, -1.0f};
    auto nn = router::select_experts_f32(withnan, nullptr, 4, 3);
    CHECK(nn.size() == 3 && nn[0].first == 3 && nn[1].first == 2 && nn[2].first == 1);
    // full underflow of every selected score -> uniform fallback, still sums to 1
    float deep[3] = {-200.0f, -200.0f, -200.0f};
    auto d = router::select_experts_f32(deep, nullptr, 3, 2);
    CHECK(d.size() == 2 && std::fabs(wsum(d) - 1.0) < 1e-6);
}

static void test_bf16_rounding_tolerance() {
    // f32 logits vs their bf16-rounded copies: with a clear margin the selection
    // is identical and weights move by at most bf16 relative precision (2^-8).
    std::mt19937 rng(7);
    std::normal_distribution<float> lg(0.0f, 2.0f);
    int compared = 0, ambiguous = 0, id_mismatch = 0;
    double max_rel = 0;
    for (int t = 0; t < 200; ++t) {
        std::vector<float> f(512), b(512);
        for (auto& v : f) v = lg(rng);
        for (size_t i = 0; i < f.size(); ++i) b[i] = router::bf16_to_f32(router::f32_to_bf16(f[i]));
        std::vector<int> ids; std::vector<double> w, sel;
        brute_force(f, {}, 10, &ids, &w, &sel);
        std::vector<double> ss(sel);
        std::sort(ss.rbegin(), ss.rend());
        // bf16 moves a logit by <= |x|*2^-9, so a score by <= max(x*s'(x))*2^-9
        // ~= 0.224*2^-9 = 4.4e-4; two experts moving apart: <= 8.8e-4. A boundary
        // gap >= 1e-3 therefore cannot flip; closer rows are legitimately ambiguous.
        if (ss[9] - ss[10] < 1e-3) { ++ambiguous; continue; }
        ++compared;
        auto a = router::select_experts_f32(f.data(), nullptr, 512, 10);
        auto c = router::select_experts_f32(b.data(), nullptr, 512, 10);
        std::set<int> sa, sc;
        for (auto& p : a) sa.insert(p.first);
        for (auto& p : c) sc.insert(p.first);
        if (sa != sc) { ++id_mismatch; continue; }
        std::map<int, float> wc;
        for (auto& p : c) wc[p.first] = p.second;
        for (auto& p : a) max_rel = std::max(max_rel, static_cast<double>(std::fabs(p.second - wc[p.first]) / p.second));
    }
    CHECK(compared > 50);
    CHECK(id_mismatch == 0);
    CHECK(max_rel < 1.0 / 256);
    std::printf("       %d/200 rows with boundary gap>=1e-3 (%d ambiguous skipped): id-set mismatches %d, "
                "max rel weight change %.2e (< 2^-8)\n",
                compared, ambiguous, id_mismatch, max_rel);
}

// =============================== arena ==========================================

static uint8_t synth_byte(uint64_t off) {  // content is a function of the file offset
    uint64_t z = off * 0x9E3779B97F4A7C15ull;
    z ^= z >> 29;
    z *= 0xBF58476D1CE4E5B9ull;
    return static_cast<uint8_t>(z >> 56);
}

struct Synth {
    std::vector<int> layers = {1, 5, 9};  // non-contiguous MoE layer ids, like the real model
    int experts = 24;
    std::map<std::pair<int, int>, ExpertRange> spans;
    uint64_t file_size = 0;
    uint64_t max_span = 0;
};

static Synth make_synth(const std::string& path) {
    Synth s;
    uint64_t off = 0;
    for (int l : s.layers)
        for (int e = 0; e < s.experts; ++e) {
            uint64_t n = 3000 + 97 * e + 13 * l;  // unequal sizes, not page multiples
            s.spans[{l, e}] = {off, n};
            s.max_span = std::max(s.max_span, n);
            off = (off + n + 63) & ~63ull;  // 64 B aligned like experts.bin
        }
    s.file_size = off;
    std::vector<uint8_t> buf(off);
    for (uint64_t i = 0; i < off; ++i) buf[i] = synth_byte(i);
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f || std::fwrite(buf.data(), 1, buf.size(), f) != buf.size()) { std::perror("synth write"); std::exit(2); }
    std::fclose(f);
    return s;
}

static SpanResolver resolver(const Synth& s) {
    return [&s](int l, int e, ExpertRange* out) {
        auto it = s.spans.find({l, e});
        if (it == s.spans.end()) return false;
        *out = it->second;
        return true;
    };
}

static bool bytes_match(const Synth& s, int l, int e, const uint8_t* p) {
    if (!p) return false;
    const ExpertRange& r = s.spans.at({l, e});
    for (uint64_t i = 0; i < r.n; ++i)
        if (p[i] != synth_byte(r.off + i)) return false;
    return true;
}

static ArenaConfig cfg_slots(const Synth& s, int n_slots, uint64_t extra = 0) {
    ArenaConfig c;
    c.slot_bytes = s.max_span;
    c.slot_align = 16384;
    c.budget_bytes = n_slots * 16384ull + extra;
    c.moe_layers = s.layers;
    return c;
}

static Synth* g_s = nullptr;

static void test_arena_budget() {
    const Synth& s = *g_s;
    auto rd = std::make_shared<PreadReader>(g_synth);
    ExpertArena a(cfg_slots(s, 4, 16383), resolver(s), rd);  // 4.99 slots of budget -> 4 slots
    CHECK(a.slot_count() == 4);
    CHECK(a.slot_bytes() == 16384);
    CHECK(a.capacity_bytes() <= 4 * 16384ull + 16383);
    size_t max_used = 0;
    bool aligned = true;
    for (int e = 0; e < s.experts; ++e) {
        const uint8_t* p = a.fetch(1, e);
        CHECK(bytes_match(s, 1, e, p));
        aligned = aligned && (reinterpret_cast<uintptr_t>(p) % 16384 == 0);
        max_used = std::max(max_used, a.used_slots());
    }
    CHECK(aligned);
    CHECK(max_used == 4);
    CHECK(a.stats().evictions == static_cast<uint64_t>(s.experts - 4));
    bool threw = false;
    try { ExpertArena tiny(cfg_slots(s, 0, 1000), resolver(s), rd); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    std::printf("       budget %llu B -> %zu slots x %llu B; max used %zu; evictions %llu\n",
                (unsigned long long)(4 * 16384ull + 16383), a.slot_count(), (unsigned long long)a.slot_bytes(),
                max_used, (unsigned long long)a.stats().evictions);
}

static void test_arena_miss_hit() {
    const Synth& s = *g_s;
    ExpertArena a(cfg_slots(s, 4), resolver(s), std::make_shared<PreadReader>(g_synth));
    const uint8_t* p = a.fetch(5, 7);
    CHECK(bytes_match(s, 5, 7, p));  // miss filled the slot with the exact file bytes
    ArenaStats st = a.stats();
    CHECK(st.misses == 1 && st.hits == 0);
    CHECK(st.bytes_read == s.spans.at({5, 7}).n);
    const uint8_t* q = a.fetch(5, 7);
    CHECK(q == p);  // hit returns the same pointer
    st = a.stats();
    CHECK(st.hits == 1 && st.misses == 1 && st.bytes_read == s.spans.at({5, 7}).n);
    CHECK(a.try_fetch(5, 7) == p);
    // cross-check against an independent pread of the same span
    const ExpertRange& r = s.spans.at({5, 7});
    std::vector<uint8_t> ref(r.n);
    PreadReader direct(g_synth);
    CHECK(direct.read(r.off, r.n, ref.data()));
    CHECK(std::memcmp(ref.data(), p, r.n) == 0);
}

static void test_arena_lru() {
    const Synth& s = *g_s;
    ExpertArena a(cfg_slots(s, 4), resolver(s), std::make_shared<PreadReader>(g_synth));
    for (int e = 0; e < 4; ++e) a.fetch(1, e);
    a.fetch(1, 0);  // touch e0 -> LRU order: e1 e2 e3 e0
    auto o = a.lru_order();
    CHECK(o.size() == 4 && o[0].second == 1 && o[1].second == 2 && o[2].second == 3 && o[3].second == 0);
    a.fetch(1, 4);  // evicts the oldest: e1
    CHECK(!a.resident(1, 1));
    CHECK(a.resident(1, 0) && a.resident(1, 2) && a.resident(1, 3) && a.resident(1, 4));
    a.fetch(1, 5);  // next oldest: e2
    CHECK(!a.resident(1, 2) && a.resident(1, 3));
    CHECK(a.stats().evictions == 2);
    // the re-fetched evictee comes back with correct bytes
    CHECK(bytes_match(s, 1, 1, a.fetch(1, 1)));
    CHECK(!a.resident(1, 3));  // ...and evicted e3, now the oldest
}

static void test_arena_pins() {
    const Synth& s = *g_s;
    ExpertArena a(cfg_slots(s, 3), resolver(s), std::make_shared<PreadReader>(g_synth));
    const uint8_t* pinned = a.fetch(9, 0, /*pin=*/true);
    for (int e = 1; e < 8; ++e) a.fetch(9, e);
    CHECK(a.resident(9, 0));                 // oldest, but pinned: never evicted
    CHECK(a.fetch(9, 0) == pinned);
    CHECK(a.fetch(9, 10, true) && a.fetch(9, 11, true));
    CHECK(a.fetch(9, 1) == nullptr);         // every slot pinned -> exhausted
    CHECK(a.stats().exhausted == 1);
    a.release(9, 10);
    CHECK(bytes_match(s, 9, 1, a.fetch(9, 1)));  // evicts the one released slot
    CHECK(!a.resident(9, 10) && a.resident(9, 0) && a.resident(9, 11));
    a.release_all();
    for (int e = 2; e < 5; ++e) a.fetch(9, e);
    CHECK(!a.resident(9, 0));                // unpinned -> evictable again
}

static void test_arena_prefetch_sync() {
    const Synth& s = *g_s;
    ExpertArena a(cfg_slots(s, 8), resolver(s), std::make_shared<PreadReader>(g_synth));
    CHECK(a.next_moe_layer(1) == 5 && a.next_moe_layer(5) == 9 && a.next_moe_layer(9) == -1);
    CHECK(a.next_moe_layer(3) == 5);  // from a non-MoE layer: next MoE layer
    // layer 1 computing with experts {0,1}; lookahead says layer 5 wants {2,3,4}
    a.fetch(1, 0, true);
    a.fetch(1, 1, true);
    size_t issued = a.prefetch_next_layer(1, {2, 3, 4});
    CHECK(issued == 3);
    CHECK(a.resident(5, 2) && a.resident(5, 3) && a.resident(5, 4));  // warmed
    CHECK(!a.resident(1, 2));  // the prefetch targets the NEXT layer, not this one
    a.release_all();
    ArenaStats before = a.stats();
    for (int e : {2, 3, 4}) CHECK(bytes_match(s, 5, e, a.fetch(5, e)));
    ArenaStats after = a.stats();
    CHECK(after.misses == before.misses);  // all hits
    CHECK(after.prefetch_hits == 3);
    CHECK(a.prefetch_next_layer(5, {2, 3}) == 2);  // layer 9 {2,3}
    CHECK(a.prefetch_next_layer(5, {2, 3}) == 0);  // already resident: touched only
    CHECK(a.stats().prefetch_resident == 2);
    CHECK(a.prefetch_next_layer(9, {0}) == 0);     // last MoE layer: no-op
    CHECK(a.prefetch(5, {99}) == 0 && a.stats().prefetch_skipped == 1);  // unknown expert
}

static void test_arena_prefetch_guards() {
    // 4 slots; 2 pinned by the current layer; prefetch 5 -> only 2 can land, and
    // the prefetch must not evict its own just-issued slots nor the pinned ones.
    const Synth& s = *g_s;
    ExpertArena a(cfg_slots(s, 4), resolver(s), std::make_shared<PreadReader>(g_synth));
    const uint8_t* p0 = a.fetch(1, 0, true);
    const uint8_t* p1 = a.fetch(1, 1, true);
    size_t issued = a.prefetch_next_layer(1, {0, 1, 2, 3, 4});
    CHECK(issued == 2);
    CHECK(a.resident(5, 0) && a.resident(5, 1));
    CHECK(!a.resident(5, 2) && !a.resident(5, 3) && !a.resident(5, 4));
    CHECK(a.stats().prefetch_skipped == 3);
    CHECK(a.fetch(1, 0) == p0 && a.fetch(1, 1) == p1 && bytes_match(s, 1, 0, p0) && bytes_match(s, 1, 1, p1));
}

static void test_arena_async() {
    const Synth& s = *g_s;
    auto rd = std::make_shared<ThreadedPreadReader>(g_synth, 3);
    ExpertArena a(cfg_slots(s, 8), resolver(s), rd);
    size_t issued = a.prefetch_next_layer(1, {0, 1, 2, 3, 4, 5});
    CHECK(issued == 6);
    // fetch blocks only until that slot lands, then returns the exact bytes
    for (int e : {5, 0, 3}) CHECK(bytes_match(s, 5, e, a.fetch(5, e)));
    // try_fetch: non-blocking poll; starts the read on a miss
    const uint8_t* p = a.try_fetch(9, 7);
    CHECK(p == nullptr);
    int spins = 0;
    while (!(p = a.try_fetch(9, 7)) && spins < 100000) { ++spins; std::this_thread::yield(); }
    CHECK(bytes_match(s, 9, 7, p));
    a.wait_idle();
    for (int e : {1, 2, 4}) CHECK(a.resident(5, e));
    CHECK(a.stats().prefetch_hits == 3);  // fetches of 5,0,3; resident() is not a use
}

static void test_arena_io_errors() {
    Synth bad = *g_s;
    bad.spans[{9, 50}] = {bad.file_size - 100, 1000};  // runs past EOF
    bad.spans[{9, 51}] = {0, 20000};                   // larger than a slot
    ExpertArena a(cfg_slots(bad, 4), resolver(bad), std::make_shared<PreadReader>(g_synth));
    size_t used0 = a.used_slots();
    CHECK(a.fetch(9, 50) == nullptr);
    CHECK(a.stats().io_errors == 1);
    CHECK(a.used_slots() == used0);       // failed slot returned to the free list
    CHECK(!a.resident(9, 50) && !a.loading(9, 50));
    CHECK(a.fetch(9, 51) == nullptr);     // oversize span rejected up front
    CHECK(a.fetch(9, 999) == nullptr);    // unknown expert
    CHECK(bytes_match(bad, 9, 3, a.fetch(9, 3)));  // arena still healthy
    // async path: failure arrives via the completion callback on a worker thread
    ExpertArena b(cfg_slots(bad, 4), resolver(bad), std::make_shared<ThreadedPreadReader>(g_synth, 2));
    CHECK(b.prefetch(9, {50}) == 1);  // nobody waiting: slot freed by complete()
    b.wait_idle();
    CHECK(b.stats().io_errors == 1 && b.used_slots() == 0);
    CHECK(b.fetch(9, 50, true) == nullptr);  // a blocked fetch() waiter: slot freed by the waiter
    CHECK(b.stats().io_errors == 2 && b.used_slots() == 0 && !b.loading(9, 50));
}

static void test_arena_decode_sim() {
    // Mini decode loop wiring router + arena: per MoE layer, route (synthetic
    // logits, n=24, k=3), fetch+pin the selection, prefetch the next layer's
    // predicted selection, "compute" (verify bytes), release. 4 client threads
    // hammer the same arena concurrently through a 3-thread async reader.
    const Synth& s = *g_s;
    auto rd = std::make_shared<ThreadedPreadReader>(g_synth, 3);
    // 32 slots for 72 experts: forces eviction, yet 4 threads x (3 pinned + 3
    // prefetching) + 4 blocking misses = 28 < 32 can never exhaust it.
    ExpertArena a(cfg_slots(s, 32), resolver(s), rd);
    std::atomic<int> bad{0}, null_ptrs{0};
    auto client = [&](int seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> lg(0.0f, 1.5f);
        auto route_layer = [&](std::vector<float>& logits) {
            for (auto& v : logits) v = lg(rng);
            std::vector<int> ids;
            for (auto& p : router::select_experts_f32(logits.data(), nullptr, s.experts, 3)) ids.push_back(p.first);
            return ids;
        };
        std::vector<float> logits(s.experts);
        for (int tok = 0; tok < 60; ++tok) {
            std::vector<int> cur = route_layer(logits);
            for (size_t li = 0; li < s.layers.size(); ++li) {
                int L = s.layers[li];
                std::vector<int> next = route_layer(logits);  // stand-in for the lookahead predictor
                std::vector<const uint8_t*> ptrs;
                for (int e : cur) ptrs.push_back(a.fetch(L, e, true));
                a.prefetch_next_layer(L, next);
                for (size_t j = 0; j < cur.size(); ++j) {
                    if (!ptrs[j]) { ++null_ptrs; continue; }
                    if (!bytes_match(s, L, cur[j], ptrs[j])) ++bad;
                }
                for (int e : cur) a.release(L, e);
                cur = next;
            }
        }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < 4; ++i) th.emplace_back(client, 100 + i);
    for (auto& t : th) t.join();
    a.wait_idle();
    ArenaStats st = a.stats();
    CHECK(bad == 0);
    CHECK(null_ptrs == 0);
    CHECK(st.exhausted == 0);
    CHECK(st.io_errors == 0);
    CHECK(a.used_slots() <= a.slot_count());
    CHECK(a.check_invariants().empty());
    std::printf("       4 threads x 60 tok x 3 layers: hits %llu misses %llu prefetch issued %llu / hit %llu, "
                "evictions %llu, %.1f KB read\n",
                (unsigned long long)st.hits, (unsigned long long)st.misses, (unsigned long long)st.prefetch_issued,
                (unsigned long long)st.prefetch_hits, (unsigned long long)st.evictions, st.bytes_read / 1024.0);
}

static void test_arena_release_all_race() {
    // release_all() while other threads sit blocked in fetch() on Loading slots:
    // caller pins and the internal waiter hold must stay separate (a shared
    // counter went negative here). Unpinned fetches; content checked only via
    // pinned re-fetch at the end, since an unpinned pointer may be recycled.
    const Synth& s = *g_s;
    ExpertArena a(cfg_slots(s, 8), resolver(s), std::make_shared<ThreadedPreadReader>(g_synth, 2));
    std::atomic<bool> stop{false};
    std::atomic<int> nulls{0};
    std::thread rel([&] { while (!stop) { a.release_all(); std::this_thread::yield(); } });
    std::vector<std::thread> th;
    for (int t = 0; t < 3; ++t)
        th.emplace_back([&, t] {
            std::mt19937 rng(t);
            for (int i = 0; i < 3000; ++i) {
                int L = s.layers[rng() % 3], e = static_cast<int>(rng() % s.experts);
                if (rng() % 4 == 0) a.prefetch(L, {e, (e + 1) % s.experts});
                else if (!a.fetch(L, e, rng() % 2 == 0)) ++nulls;
            }
        });
    for (auto& x : th) x.join();
    stop = true;
    rel.join();
    a.wait_idle();
    std::string inv = a.check_invariants();
    CHECK(inv.empty());
    if (!inv.empty()) std::printf("       invariant: %s\n", inv.c_str());
    a.release_all();
    for (int e = 0; e < 8; ++e) CHECK(bytes_match(s, 9, e, a.fetch(9, e, true)));
    CHECK(a.check_invariants().empty());
    std::printf("       3 fetch threads x 3000 ops vs release_all spinner: %d exhausted fetches, invariants %s\n",
                nulls.load(), inv.empty() ? "ok" : "BROKEN");
}

// Reader whose completions fire only when the test says so (deterministic IO timing).
struct GatedReader : ExpertReader {
    PreadReader inner;
    std::mutex m;
    struct J { uint64_t off, n; uint8_t* dst; Done done; };
    std::vector<J> q;
    explicit GatedReader(const std::string& path) : inner(path) {}
    bool read(uint64_t off, uint64_t n, uint8_t* dst) override { return inner.read(off, n, dst); }
    void read_async(uint64_t off, uint64_t n, uint8_t* dst, Done done) override {
        std::lock_guard<std::mutex> lk(m);
        q.push_back({off, n, dst, std::move(done)});
    }
    size_t pending() { std::lock_guard<std::mutex> lk(m); return q.size(); }
    void fire_all() {
        std::vector<J> jobs;
        { std::lock_guard<std::mutex> lk(m); jobs.swap(q); }
        for (auto& j : jobs) j.done(inner.read(j.off, j.n, j.dst));
    }
};

static void test_arena_release_all_vs_waiter() {
    // Targeted regression: a fetch() blocked on a Loading slot; the read
    // completes and release_all() races the waiter's wake-up. The internal
    // waiter hold must be independent of caller pins: with one shared counter,
    // release_all() zeroed it and the waiter's own decrement drove it to -1
    // (pre-fix code: 400/400 iterations broken). Unpinned fetches, so the check
    // is sound whichever thread wins the lock. (A pinned variant cannot be
    // judged from outside: if fetch() returns first, release_all() may legally
    // drop that pin.)
    const Synth& s = *g_s;
    auto gr = std::make_shared<GatedReader>(g_synth);
    ExpertArena a(cfg_slots(s, 4), resolver(s), gr);
    int broken = 0, bad_bytes = 0;
    for (int it = 0; it < 400; ++it) {
        int L = s.layers[it % 3], e = (it / 3) % s.experts;  // 72 keys through 4 slots: always a miss
        const uint8_t* p = nullptr;
        std::thread t([&] { p = a.fetch(L, e); });
        while (gr->pending() == 0) std::this_thread::yield();
        gr->fire_all();
        a.release_all();  // usually lands before the waiter wakes up
        t.join();
        if (!bytes_match(s, L, e, p)) ++bad_bytes;  // single client: nothing can evict it yet
        if (!a.check_invariants().empty()) ++broken;
    }
    CHECK(broken == 0);
    CHECK(bad_bytes == 0);
    std::printf("       400 gated completions raced with release_all: invariant breaks %d, bad bytes %d\n", broken,
                bad_bytes);
}


// ---- lever 4: IO priority, demand request, unused-prefetch demotion ------------------

// Gated reader that records each job's priority and supports promote().
struct PrioGatedReader : ExpertReader {
    PreadReader inner;
    std::mutex m;
    struct J { uint64_t off, n; uint8_t* dst; Done done; IoPrio prio; };
    std::vector<J> q;
    std::atomic<int> promotions{0};
    explicit PrioGatedReader(const std::string& path) : inner(path) {}
    bool read(uint64_t off, uint64_t n, uint8_t* dst) override { return inner.read(off, n, dst); }
    void read_async(uint64_t off, uint64_t n, uint8_t* dst, Done done) override {
        read_async_prio(off, n, dst, std::move(done), IoPrio::Demand);
    }
    void read_async_prio(uint64_t off, uint64_t n, uint8_t* dst, Done done, IoPrio p) override {
        std::lock_guard<std::mutex> lk(m);
        q.push_back({off, n, dst, std::move(done), p});
    }
    bool promote(const uint8_t* dst) override {
        std::lock_guard<std::mutex> lk(m);
        for (auto& j : q)
            if (j.dst == dst && j.prio == IoPrio::Prefetch) {
                j.prio = IoPrio::Demand;
                ++promotions;
                return true;
            }
        return false;
    }
    size_t pending(IoPrio p) {
        std::lock_guard<std::mutex> lk(m);
        size_t n = 0;
        for (auto& j : q) n += j.prio == p;
        return n;
    }
    size_t pending() { std::lock_guard<std::mutex> lk(m); return q.size(); }
    void fire_all() {
        std::vector<J> jobs;
        { std::lock_guard<std::mutex> lk(m); jobs.swap(q); }
        for (auto& j : jobs) j.done(inner.read(j.off, j.n, j.dst));
    }
};

static void test_reader_priority() {
    // One worker, blocked inside job 0's completion; then queue P1, P2 (Prefetch) and D1
    // (Demand), promote P2. Release: completion order must be D1, P2, P1.
    const Synth& s = *g_s;
    ThreadedPreadReader rd(g_synth, 1);
    std::mutex m;
    std::condition_variable cv;
    bool started = false, gate = false;
    std::vector<std::string> order;
    std::vector<std::vector<uint8_t>> buf(4, std::vector<uint8_t>(s.max_span));
    auto span = [&](int e) { return s.spans.at({1, e}); };
    auto rec = [&](const char* name) {
        return [&, name](bool ok) {
            std::lock_guard<std::mutex> lk(m);
            order.push_back(ok ? name : "FAIL");
            cv.notify_all();
        };
    };
    rd.read_async_prio(span(0).off, span(0).n, buf[0].data(), [&](bool) {
        std::unique_lock<std::mutex> lk(m);
        started = true;
        cv.notify_all();
        cv.wait(lk, [&] { return gate; });
    }, IoPrio::Demand);
    {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return started; });  // the worker is now parked in job 0
    }
    rd.read_async_prio(span(1).off, span(1).n, buf[1].data(), rec("P1"), IoPrio::Prefetch);
    rd.read_async_prio(span(2).off, span(2).n, buf[2].data(), rec("P2"), IoPrio::Prefetch);
    rd.read_async_prio(span(3).off, span(3).n, buf[3].data(), rec("D1"), IoPrio::Demand);
    CHECK(rd.promote(buf[2].data()));
    CHECK(!rd.promote(buf[2].data()));   // already in the demand queue
    CHECK(!rd.promote(buf[0].data()));   // running, not queued
    {
        std::unique_lock<std::mutex> lk(m);
        gate = true;
        cv.notify_all();
        cv.wait(lk, [&] { return order.size() == 3; });
    }
    CHECK(order.size() == 3 && order[0] == "D1" && order[1] == "P2" && order[2] == "P1");
    for (int e = 1; e < 4; ++e)
        for (uint64_t i = 0; i < span(e).n; ++i)
            if (buf[size_t(e)][i] != synth_byte(span(e).off + i)) { CHECK(false); break; }
    std::printf("       1 worker: queued P1,P2(prefetch) D1(demand), promote(P2) -> order %s,%s,%s\n",
                order.size() > 0 ? order[0].c_str() : "-", order.size() > 1 ? order[1].c_str() : "-",
                order.size() > 2 ? order[2].c_str() : "-");
}

static void test_arena_request_sync() {
    const Synth& s = *g_s;
    {
        ExpertArena a(cfg_slots(s, 6), resolver(s), std::make_shared<PreadReader>(g_synth));
        CHECK(a.request(1, {0, 1, 2}) == 3);
        ArenaStats st = a.stats();
        CHECK(st.demand_issued == 3 && st.misses == 0 && st.hits == 0);
        CHECK(a.resident(1, 0) && a.resident(1, 1) && a.resident(1, 2));
        CHECK(bytes_match(s, 1, 0, a.fetch(1, 0)));   // first use of a requested slot: a MISS
        st = a.stats();
        CHECK(st.misses == 1 && st.hits == 0);
        a.fetch(1, 0);                                  // second use: a hit
        st = a.stats();
        CHECK(st.misses == 1 && st.hits == 1);
        CHECK(bytes_match(s, 1, 1, a.fetch(1, 1)) && bytes_match(s, 1, 2, a.fetch(1, 2)));
        CHECK(a.request(1, {0, 1, 2}) == 0);           // all resident: nothing issued
        st = a.stats();
        CHECK(st.misses == 3 && st.hits == 1 && st.demand_issued == 3);
        CHECK(a.request(1, {99}) == 0);                // unknown expert: left to fetch() to report
        CHECK(a.check_invariants().empty());
    }
    {
        // Same fetch sequence with and without request(): identical hit/miss/byte counts.
        ExpertArena a(cfg_slots(s, 6), resolver(s), std::make_shared<PreadReader>(g_synth));
        ExpertArena b(cfg_slots(s, 6), resolver(s), std::make_shared<PreadReader>(g_synth));
        const std::vector<std::vector<int>> layers = {{0, 3, 5}, {1, 3, 7}, {0, 2, 9}, {4, 5, 6}};
        for (const auto& ids : layers) {
            a.request(5, ids);
            for (int e : ids) { a.fetch(5, e); b.fetch(5, e); }
        }
        const ArenaStats sa = a.stats(), sb = b.stats();
        CHECK(sa.misses == sb.misses && sa.hits == sb.hits && sa.bytes_read == sb.bytes_read);
    }
    {
        // Guards: never evicts a pinned slot or a slot this call touched/claimed.
        ExpertArena a(cfg_slots(s, 4), resolver(s), std::make_shared<PreadReader>(g_synth));
        a.fetch(5, 0, /*pin=*/true);
        for (int e = 1; e < 4; ++e) a.fetch(5, e);
        CHECK(a.request(9, {0, 1, 2, 3, 4}) == 2);    // 4 slots, 1 pinned, cap 4/2 = 2 claims
        CHECK(a.resident(5, 0) && a.resident(9, 0) && a.resident(9, 1) && !a.resident(9, 2));
        a.release_all();
        ExpertArena c(cfg_slots(s, 4), resolver(s), std::make_shared<PreadReader>(g_synth));
        c.fetch(5, 0);
        c.fetch(5, 1);
        CHECK(c.request(9, {0, 1, 2}) == 2);           // cap 2: (9,0),(9,1) into the free slots
        CHECK(c.request(5, {0, 1, 4}) == 1);           // touches (5,0),(5,1); (5,4) evicts the LRU (9,0)
        CHECK(c.resident(5, 0) && c.resident(5, 1) && c.resident(5, 4) && !c.resident(9, 0));
        CHECK(c.check_invariants().empty());
    }
}

static void test_arena_request_async() {
    const Synth& s = *g_s;
    auto gr = std::make_shared<PrioGatedReader>(g_synth);
    ExpertArena a(cfg_slots(s, 16), resolver(s), gr);
    // Prefetch of the next layer is queued first, then this layer's demand request:
    // all 3 demand reads are in flight together (not one blocking fetch at a time) and
    // carry Demand priority; the prefetch reads stay Prefetch.
    CHECK(a.prefetch(5, {0, 1}) == 2);
    CHECK(a.request(1, {0, 1, 2}) == 3);
    CHECK(gr->pending(IoPrio::Demand) == 3 && gr->pending(IoPrio::Prefetch) == 2);
    // request() of an expert whose prefetch is still queued promotes it.
    CHECK(a.request(5, {1}) == 0);
    CHECK(gr->promotions == 1 && a.stats().promoted == 1);
    CHECK(gr->pending(IoPrio::Demand) == 4 && gr->pending(IoPrio::Prefetch) == 1);
    // fetch() on a still-queued prefetch promotes it too, then blocks until it lands.
    const uint8_t* p = nullptr;
    std::thread t([&] { p = a.fetch(5, 0); });
    while (gr->promotions < 2) std::this_thread::yield();
    gr->fire_all();
    t.join();
    CHECK(bytes_match(s, 5, 0, p));
    for (int e = 0; e < 3; ++e) CHECK(bytes_match(s, 1, e, a.fetch(1, e)));
    ArenaStats st = a.stats();
    CHECK(st.promoted == 2 && st.prefetch_hits == 1 && st.misses == 3 && st.demand_issued == 3);
    CHECK(st.wait_count >= 1);   // fetch(5,0) had to block on the in-flight read
    // In-flight cap: at most half the arena is Loading via request().
    CHECK(a.request(9, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}) == 8);
    gr->fire_all();
    a.wait_idle();
    CHECK(a.check_invariants().empty());
    std::printf("       demand x3 in flight at once; promotions %llu; wait_count %llu; cap 8/16 in flight\n",
                (unsigned long long)st.promoted, (unsigned long long)st.wait_count);
}

static void test_arena_demote_unused() {
    const Synth& s = *g_s;
    auto run = [&](bool demote) {
        ArenaConfig c = cfg_slots(s, 4);
        c.demote_unused_prefetch = demote;
        ExpertArena a(c, resolver(s), std::make_shared<PreadReader>(g_synth));
        a.fetch(1, 0);
        a.fetch(1, 1);
        CHECK(a.prefetch(5, {0, 1}) == 2);     // arena full: (1,0) (1,1) (5,0) (5,1)
        a.fetch(5, 0);                          // prediction right for (5,0), wrong for (5,1)
        a.end_layer(5);
        a.end_layer(5);                         // idempotent
        const auto o = a.lru_order();
        a.fetch(9, 0);                          // one miss -> one eviction
        return std::make_tuple(o, a.resident(1, 0), a.resident(5, 1), a.stats().prefetch_wasted, a.check_invariants());
    };
    auto [o1, r10_on, r51_on, w_on, inv_on] = run(true);
    CHECK(o1.size() == 4 && o1[0] == std::make_pair(5, 1));   // demoted to the LRU end
    CHECK(r10_on && !r51_on && w_on == 1 && inv_on.empty());  // the misprediction went, not (1,0)
    auto [o2, r10_off, r51_off, w_off, inv_off] = run(false);
    CHECK(o2.size() == 4 && o2[0] == std::make_pair(1, 0));   // plain LRU
    CHECK(!r10_off && r51_off && w_off == 0 && inv_off.empty());
    // With plain LRU an unused prefetch still counts as wasted when it is finally evicted.
    ArenaConfig c = cfg_slots(s, 2);
    ExpertArena b(c, resolver(s), std::make_shared<PreadReader>(g_synth));
    b.prefetch(5, {3});
    b.fetch(1, 0);
    b.fetch(1, 1);                              // evicts (5,3), never used
    CHECK(b.stats().prefetch_wasted == 1);
    std::printf("       demote on: LRU end = (5,1) -> evicted first; off: (1,0) evicted, (5,1) kept\n");
}

// perf2-prefetch-budget: prefetch(layer, ids, max_reads, &kept) walks ids in the GIVEN order,
// touches resident targets for free, starts at most max_reads reads (submitted in that order, so a
// FIFO prefetch queue reads the first ids first), drops the remaining non-resident targets
// (stats.prefetch_over_budget), keeps demote bookkeeping and traces only the kept ids.
static void test_arena_prefetch_budget() {
    const Synth& s = *g_s;
    auto gr = std::make_shared<GatedReader>(g_synth);
    ArenaConfig c = cfg_slots(s, 12);
    c.demote_unused_prefetch = true;
    const std::string tpath = g_synth + ".pfbudget.trace.bin";
    c.trace_path = tpath;
    {
        ExpertArena a(c, resolver(s), gr);
        // (5,4) and (5,2) resident first (demand fetch through the gate)
        for (int e : {4, 2}) {
            const uint8_t* p = nullptr;
            std::thread t([&] { p = a.fetch(5, e); });
            while (gr->pending() == 0) std::this_thread::yield();
            gr->fire_all();
            t.join();
            CHECK(bytes_match(s, 5, e, p));
        }
        const ArenaStats st0 = a.stats();
        // vote order 7, 4 (resident), 3, 2 (resident), 9, 1; budget 2 -> reads 7, 3; drop 9, 1
        std::vector<int> kept;
        CHECK(a.prefetch(5, {7, 4, 3, 2, 9, 1}, 2, &kept) == 2);
        CHECK((kept == std::vector<int>{7, 4, 3, 2}));
        {
            std::lock_guard<std::mutex> lk(gr->m);
            CHECK(gr->q.size() == 2 && gr->q[0].off == s.spans.at({5, 7}).off && gr->q[1].off == s.spans.at({5, 3}).off);
        }
        ArenaStats st = a.stats();
        CHECK(st.prefetch_issued - st0.prefetch_issued == 2 && st.prefetch_resident - st0.prefetch_resident == 2);
        CHECK(st.prefetch_over_budget == 2 && st.prefetch_skipped == st0.prefetch_skipped);
        CHECK(!a.resident(5, 9) && !a.resident(5, 1));
        // budget 0: resident / in-flight targets still touched, nothing read
        CHECK(a.prefetch(5, {1, 7, 4}, 0, &kept) == 0 && (kept == std::vector<int>{7, 4}));
        CHECK(a.stats().prefetch_over_budget == 3 && gr->pending() == 2);
        // budget above the misses: every target, none dropped, == plain prefetch
        CHECK(a.prefetch(9, {5, 0, 11}, 8, &kept) == 3 && (kept == std::vector<int>{5, 0, 11}));
        CHECK(a.stats().prefetch_over_budget == 3);
        {
            std::lock_guard<std::mutex> lk(gr->m);
            CHECK(gr->q.size() == 5 && gr->q[2].off == s.spans.at({9, 5}).off && gr->q[4].off == s.spans.at({9, 11}).off);
        }
        // unknown expert in the budget: kept (as the plain call reports it), skipped, no read spent
        CHECK(a.prefetch(1, {99, 6}, 1, &kept) == 1 && (kept == std::vector<int>{99, 6}) && a.stats().prefetch_skipped == st0.prefetch_skipped + 1);
        gr->fire_all();
        a.wait_idle();
        // demote bookkeeping: (5,7) used, (5,3) not -> wasted at end_layer(5), next victim
        CHECK(bytes_match(s, 5, 7, a.fetch(5, 7)));
        a.end_layer(5);
        CHECK(a.stats().prefetch_wasted == 1 && a.lru_order().front() == std::make_pair(5, 3));
        CHECK(a.check_invariants().empty());
    }
    // trace: the kept ids, in call order
    uint32_t ns = 0;
    const std::vector<arena_replay::Rec> recs = arena_replay::load_trace(tpath, &ns);
    std::vector<std::vector<uint32_t>> pf;
    for (size_t i = 0; i < recs.size(); ++i)
        if (recs[i].op == arena_trace::Prefetch) {
            std::vector<uint32_t> ids;
            for (uint32_t k = 0; k < recs[i].arg; ++k) ids.push_back(recs[i + 1 + k].arg);
            pf.push_back(ids);
        }
    CHECK(pf.size() == 4);
    if (pf.size() == 4) {
        CHECK((pf[0] == std::vector<uint32_t>{7, 4, 3, 2}) && (pf[1] == std::vector<uint32_t>{7, 4}));
        CHECK((pf[2] == std::vector<uint32_t>{5, 0, 11}) && (pf[3] == std::vector<uint32_t>{99, 6}));
    }
    std::remove(tpath.c_str());
    // Unbudgeted prefetch() unchanged: SIZE_MAX budget == the plain call (same counters / order).
    auto run = [&](bool budget_api) {
        ExpertArena a(cfg_slots(s, 6), resolver(s), std::make_shared<PreadReader>(g_synth));
        a.fetch(1, 0);
        size_t n = budget_api ? a.prefetch(5, {3, 1, 2, 0, 8, 9, 10}, SIZE_MAX) : a.prefetch(5, {3, 1, 2, 0, 8, 9, 10});
        return std::make_tuple(n, a.stats().prefetch_issued, a.stats().prefetch_skipped, a.lru_order(), a.check_invariants());
    };
    CHECK(run(true) == run(false));
    std::printf("       vote-ordered budget 2: reads (5,7),(5,3) queued in order; 2 resident touched; 2 dropped; "
                "trace keeps the kept ids; demote still wastes the unused budgeted read\n");
}

// ---- wave fetch (prefill expert-union batching) ------------------------------------------
static void test_arena_wave_parallel() {
    // ONE wave: every miss is submitted before anything waits. With a gated reader nothing
    // completes until the test fires, so a fetch-one-then-wait loop would leave exactly one
    // read pending; the wave leaves all of them pending, then pins all.
    const Synth& s = *g_s;
    auto gr = std::make_shared<GatedReader>(g_synth);
    ExpertArena a(cfg_slots(s, 16), resolver(s), gr);
    const std::vector<int> ids = {3, 0, 7, 11, 2, 9};
    ExpertWave w;
    a.wave_begin(5, ids, w);
    CHECK(gr->pending() == ids.size());   // all reads in flight at once
    CHECK(w.ids == ids && w.misses == ids.size() && w.deferred.empty() && w.unknown.empty());
    std::vector<const uint8_t*> ptrs;
    bool ok = false;
    std::thread t([&] { ok = a.wave_finish(w, ptrs); });
    while (gr->pending() == 0) std::this_thread::yield();
    gr->fire_all();
    t.join();
    CHECK(ok && ptrs.size() == ids.size());
    bool bytes = true;
    for (size_t i = 0; i < ids.size(); ++i) bytes = bytes && bytes_match(s, 5, ids[i], ptrs[i]);
    CHECK(bytes);
    CHECK(a.pinned_slots() == ids.size());
    CHECK(a.stats().misses == ids.size() && a.stats().waves == 1);
    for (int e : ids) a.release(5, e);
    CHECK(a.pinned_slots() == 0 && a.check_invariants().empty());
    // second wave over a superset: the 6 are hits, only the 2 new ones are read
    ExpertWave w2;
    a.wave_begin(5, {0, 1, 2, 3, 7, 9, 11, 12}, w2);
    CHECK(w2.misses == 2 && gr->pending() == 2);
    gr->fire_all();
    CHECK(a.wave_finish(w2, ptrs) && ptrs.size() == 8 && bytes_match(s, 5, 12, ptrs[7]));
    for (int e : w2.ids) a.release(5, e);
    CHECK(a.pinned_slots() == 0 && a.check_invariants().empty());
}

static void test_arena_wave_holds_union() {
    // 4 slots full of {0,1,2,3}; 0 and 1 are the LRU-oldest. A wave over {0,1,8,9} must evict
    // 2 and 3 (not the union members 0 / 1): resident members are held before misses claim.
    // (A fetch loop in ascending id order would evict 2,3 as well here, but a prefetch or a
    // later id could take 0 / 1 -- see the prefetch-between check below.)
    const Synth& s = *g_s;
    ExpertArena a(cfg_slots(s, 4), resolver(s), std::make_shared<PreadReader>(g_synth));
    for (int e = 0; e < 4; ++e) a.fetch(1, e);
    ExpertWave w;
    a.wave_begin(1, {8, 9, 0, 1}, w);       // misses first in request order: still must not evict 0/1
    CHECK(w.misses == 2 && w.ids.size() == 4);
    // a prefetch issued while the wave is open cannot evict the held union either
    CHECK(a.prefetch(5, {0, 1, 2}) == 0 && a.stats().prefetch_skipped == 3);
    std::vector<const uint8_t*> ptrs;
    CHECK(a.wave_finish(w, ptrs));
    CHECK(a.resident(1, 0) && a.resident(1, 1) && a.resident(1, 8) && a.resident(1, 9));
    CHECK(!a.resident(1, 2) && !a.resident(1, 3));
    CHECK(bytes_match(s, 1, 0, ptrs[2]) && bytes_match(s, 1, 9, ptrs[1]));
    CHECK(a.stats().misses == 4 + 2);       // 4 fills + the 2 wave misses; 0/1 never re-read
    for (int e : w.ids) a.release(1, e);
    CHECK(a.check_invariants().empty() && a.pinned_slots() == 0);
}

static void test_arena_wave_exhaustion() {
    // Union larger than what the arena can hold: the wave takes what fits, defers the rest;
    // after release the deferred part goes in a second wave. Pinned slots are never taken.
    const Synth& s = *g_s;
    ExpertArena a(cfg_slots(s, 5), resolver(s), std::make_shared<ThreadedPreadReader>(g_synth, 3));
    CHECK(a.fetch(9, 20, /*pin=*/true) != nullptr);   // e.g. the previous layer's pins
    CHECK(a.fetch(9, 21, /*pin=*/true) != nullptr);
    std::vector<int> want = {0, 1, 2, 3, 4, 5, 6};
    std::vector<int> done;
    int waves = 0;
    std::vector<const uint8_t*> ptrs;
    bool bytes = true;
    ExpertWave w;
    a.wave_begin(1, want, w);
    CHECK(w.ids.size() == 3 && w.deferred.size() == 4 && a.stats().exhausted == 4);
    CHECK(a.wave_finish(w, ptrs));
    ++waves;
    for (size_t i = 0; i < w.ids.size(); ++i) bytes = bytes && bytes_match(s, 1, w.ids[i], ptrs[i]);
    CHECK(a.resident(9, 20) && a.resident(9, 21));   // pinned: untouched
    for (int e : w.ids) { done.push_back(e); a.release(1, e); }
    a.release(9, 20);
    a.release(9, 21);
    std::vector<int> rest = w.deferred;
    while (!rest.empty()) {
        ExpertWave x;
        a.wave_begin(1, rest, x);
        CHECK(!x.ids.empty());
        CHECK(a.wave_finish(x, ptrs));
        ++waves;
        for (size_t i = 0; i < x.ids.size(); ++i) bytes = bytes && bytes_match(s, 1, x.ids[i], ptrs[i]);
        for (int e : x.ids) { done.push_back(e); a.release(1, e); }
        rest = x.deferred;
    }
    std::sort(done.begin(), done.end());
    CHECK(done == want && bytes && waves == 2);   // 3 slots free at first, then all 5: 3 + 4
    CHECK(a.pinned_slots() == 0 && a.check_invariants().empty());
    std::printf("       7 experts through 5 slots (2 pinned at first): %d waves, %llu ids deferred in total\n", waves,
                (unsigned long long)a.stats().exhausted);
}

static void test_arena_wave_errors() {
    // Unknown / oversize ids are reported, not claimed; a failed read fails the whole wave
    // with nothing pinned and every slot back on the free list.
    Synth bad = *g_s;
    bad.spans[{9, 50}] = {bad.file_size - 100, 1000};  // runs past EOF
    bad.spans[{9, 51}] = {0, 20000};                   // larger than a slot
    ExpertArena a(cfg_slots(bad, 6), resolver(bad), std::make_shared<ThreadedPreadReader>(g_synth, 2));
    ExpertWave w;
    a.wave_begin(9, {1, 999, 51, 2}, w);
    CHECK(w.unknown.size() == 2 && w.ids.size() == 2);
    std::vector<const uint8_t*> ptrs;
    a.wave_abort(w);                                    // error path: drop holds, pin nothing
    CHECK(a.pinned_slots() == 0 && a.check_invariants().empty());
    CHECK(a.resident(9, 1) && a.resident(9, 2));        // the reads still landed (cached, unpinned)
    a.wave_begin(9, {3, 50, 4}, w);
    CHECK(!a.wave_finish(w, ptrs) && ptrs.empty());
    CHECK(a.stats().io_errors == 1 && a.pinned_slots() == 0);
    CHECK(!a.resident(9, 50) && !a.loading(9, 50));
    CHECK(a.check_invariants().empty());
    a.wave_abort(w);                                    // not open: no-op
    // still healthy
    a.wave_begin(9, {3, 5}, w);
    CHECK(a.wave_finish(w, ptrs) && bytes_match(bad, 9, 5, ptrs[1]));
    a.release(9, 3);
    a.release(9, 5);
    CHECK(a.pinned_slots() == 0 && a.check_invariants().empty() && a.used_slots() <= a.slot_count());
    bool threw = false;
    ExpertWave o;
    a.wave_begin(9, {6}, o);
    try { a.wave_begin(9, {7}, o); } catch (const std::logic_error&) { threw = true; }   // still open
    CHECK(threw);
    a.wave_abort(o);
    CHECK(a.check_invariants().empty());
}

// ---- warm-start snapshot tests ---------------------------------------------------------

static uint16_t snap_u16(const std::vector<uint8_t>& b, size_t o) {
    return uint16_t(uint16_t(b[o]) | (uint16_t(b[o + 1]) << 8));
}
static uint32_t snap_u32(const std::vector<uint8_t>& b, size_t o) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= uint32_t(b[o + size_t(i)]) << (8 * i);
    return v;
}
static uint64_t snap_u64(const std::vector<uint8_t>& b, size_t o) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= uint64_t(b[o + size_t(i)]) << (8 * i);
    return v;
}
static void snap_put_u32(std::vector<uint8_t>& b, size_t o, uint32_t v) {
    for (int i = 0; i < 4; ++i) b[o + size_t(i)] = uint8_t((v >> (8 * i)) & 0xFFu);
}
static void snap_put_u64(std::vector<uint8_t>& b, size_t o, uint64_t v) {
    for (int i = 0; i < 8; ++i) b[o + size_t(i)] = uint8_t((v >> (8 * i)) & 0xFFu);
}
static uint64_t snap_fnv(const uint8_t* p, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= uint64_t(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}
static std::vector<uint8_t> read_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}
static bool write_bytes(const std::string& path, const std::vector<uint8_t>& b) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
    return bool(f);
}

struct CountingReader : ExpertReader {
    PreadReader inner;
    int reads = 0;
    uint64_t bytes = 0;
    explicit CountingReader(const std::string& path) : inner(path) {}
    bool read(uint64_t off, uint64_t n, uint8_t* dst) override {
        ++reads;
        bytes += n;
        return inner.read(off, n, dst);
    }
    void read_async(uint64_t off, uint64_t n, uint8_t* dst, Done done) override {
        done(read(off, n, dst));
    }
};

static void test_arena_snapshot_roundtrip() {
    const Synth& s = *g_s;
    const std::string path = g_synth + ".snapshot.bin";
    const std::string path2 = path + ".2";
    std::remove(path.c_str());
    std::remove(path2.c_str());
    const uint64_t mhash = 0x123456789abcdef0ull, ebytes = 424242;
    auto rd = std::make_shared<PreadReader>(g_synth);
    ExpertArena a(cfg_slots(s, 32), resolver(s), rd);
    const std::vector<std::pair<int, int>> fetched = {{1, 0}, {1, 1}, {5, 2}, {9, 3}, {5, 4}, {1, 6}};
    for (auto [l, e] : fetched) CHECK(bytes_match(s, l, e, a.fetch(l, e)));
    CHECK(a.prefetch(9, {7}) == 1);  // prefetched-only entry
    a.wait_idle();
    const size_t used = a.used_slots();
    const auto order = a.lru_order();
    CHECK(used == fetched.size() + 1 && order.size() == used);
    std::string err = "stale";
    CHECK(a.save_snapshot(path, mhash, ebytes, &err) && err.empty());
    const std::vector<uint8_t> raw = read_bytes(path);
    CHECK(raw.size() == 96 + 16 * used);
    if (raw.size() == 96 + 16 * used) {
        CHECK(std::memcmp(raw.data(), "NEMOAW01", 8) == 0);
        CHECK(snap_u32(raw, 8) == 1 && snap_u32(raw, 12) == 96);
        CHECK(snap_u64(raw, 16) == mhash && snap_u64(raw, 24) == ebytes);
        CHECK(snap_u64(raw, 32) == a.slot_bytes());
        CHECK(snap_u64(raw, 40) == a.slot_bytes() * uint64_t(a.slot_count()));
        CHECK(snap_u32(raw, 48) == uint32_t(a.slot_count()) && snap_u32(raw, 52) == uint32_t(used));
        CHECK(snap_u64(raw, 56) != 0);
        CHECK(snap_u64(raw, 64) == snap_fnv(raw.data() + 96, raw.size() - 96));
        bool reserved_zero = true;
        for (size_t i = 80; i < 96; ++i) reserved_zero = reserved_zero && raw[i] == 0;
        CHECK(reserved_zero);
        bool order_ok = true;
        for (size_t i = 0; i < order.size(); ++i) {
            const uint8_t* r = raw.data() + 96 + 16 * i;
            order_ok = order_ok && int(snap_u16(raw, 96 + 16 * i + 4)) == order[i].first &&
                       int(snap_u16(raw, 96 + 16 * i + 6)) == order[i].second;
            (void)r;
        }
        CHECK(order_ok);
        const uint8_t* last = raw.data() + 96 + 16 * (used - 1);
        CHECK((last[12] & 0x01) == 1);  // prefetched-only entry sits MRU/body tail with flag bit0
        bool rsvd_zero = true;
        for (size_t i = 0; i < used; ++i) {
            const uint8_t* r = raw.data() + 96 + 16 * i;
            rsvd_zero = rsvd_zero && r[13] == 0 && r[14] == 0 && r[15] == 0;
        }
        CHECK(rsvd_zero);
    }

    // Restore into a fresh arena with a counting reader.
    auto cr = std::make_shared<CountingReader>(g_synth);
    ExpertArena b(cfg_slots(s, 32), resolver(s), cr);
    ArenaRestoreResult rr = b.restore_snapshot(path, mhash, ebytes, cr, true, 100);
    CHECK(rr.ok && !rr.missing && rr.error.empty());
    CHECK(rr.entries == used && rr.created_us == snap_u64(raw, 56));
    uint64_t sum_spans = 0;
    for (auto [l, e] : order) sum_spans += s.spans.at({l, e}).n;
    CHECK(rr.bytes == sum_spans);
    b.wait_restore();
    CHECK(b.used_slots() == used);
    CHECK(b.lru_order() == order);
    CHECK(b.check_invariants().empty());
    ArenaStats st = b.stats();
    CHECK(st.warm_restored == used && st.warm_failed == 0);
    CHECK(st.warm_bytes == sum_spans && st.bytes_read == 0 && st.io_errors == 0);
    CHECK(cr->reads == int(used) && cr->bytes == sum_spans);
    // Second save is byte-identical except created_unix_us (bytes 56..63).
    CHECK(b.save_snapshot(path2, mhash, ebytes));
    const std::vector<uint8_t> raw2 = read_bytes(path2);
    bool identical = raw2.size() == raw.size();
    for (size_t i = 0; identical && i < raw.size(); ++i)
        if (i < 56 || i >= 64) identical = raw[i] == raw2[i];
    CHECK(identical);

    // Re-fetch every key: hits, no new reads; only the prefetched flag hit is counted.
    for (auto [l, e] : order) CHECK(bytes_match(s, l, e, b.fetch(l, e)));
    st = b.stats();
    CHECK(st.hits == used && st.misses == 0 && st.bytes_read == 0 && st.prefetch_hits == 1);
    CHECK(cr->reads == int(used));

    // load_prefetched=false drops flag bit0: the prefetched-only entry is a plain hit.
    auto cr2 = std::make_shared<CountingReader>(g_synth);
    ExpertArena c(cfg_slots(s, 32), resolver(s), cr2);
    CHECK(c.restore_snapshot(path, mhash, ebytes, cr2, false, 100).ok);
    c.wait_restore();
    for (auto [l, e] : order) CHECK(bytes_match(s, l, e, c.fetch(l, e)));
    CHECK(c.stats().prefetch_hits == 0 && c.stats().misses == 0);

    // Restore into a non-empty arena is rejected.
    ExpertArena d(cfg_slots(s, 32), resolver(s), std::make_shared<PreadReader>(g_synth));
    d.fetch(1, 0);
    CHECK(!d.restore_snapshot(path, mhash, ebytes, std::make_shared<PreadReader>(g_synth), true, 100).ok);
    std::remove(path.c_str());
    std::remove(path2.c_str());
}

static void test_arena_snapshot_corrupt() {
    const Synth& s = *g_s;
    const std::string path = g_synth + ".corrupt.bin";
    const uint64_t mhash = 0xfeedfacecafebeefull, ebytes = 99999;
    std::remove(path.c_str());
    {
        ExpertArena a(cfg_slots(s, 16), resolver(s), std::make_shared<PreadReader>(g_synth));
        for (int e = 0; e < 8; ++e) a.fetch(1, e);
        a.wait_idle();
        CHECK(a.save_snapshot(path, mhash, ebytes));
    }
    const std::vector<uint8_t> good = read_bytes(path);
    const uint32_t n_slots = snap_u32(good, 48), n_entries = snap_u32(good, 52);
    CHECK(good.size() == 96 + 16 * n_entries);
    auto expect_reject = [&](const std::string& tag, const std::vector<uint8_t>& bytes, uint64_t mh, uint64_t eb) {
        const bool ok_write = write_bytes(path, bytes);
        CHECK(ok_write);
        auto cr = std::make_shared<CountingReader>(g_synth);
        ExpertArena a(cfg_slots(s, 16), resolver(s), cr);
        ArenaRestoreResult rr = a.restore_snapshot(path, mh, eb, cr, true, 100);
        CHECK(!rr.ok && !rr.missing);
        CHECK(a.used_slots() == 0 && a.check_invariants().empty() && a.stats().warm_restored == 0);
        const uint8_t* p = a.fetch(1, 0);  // first fetch is a normal miss
        CHECK(bytes_match(s, 1, 0, p) && a.stats().misses == 1 && a.stats().bytes_read == s.spans.at({1, 0}).n);
        if (!rr.ok) std::printf("      %-24s -> %s\n", tag.c_str(), rr.error.c_str());
    };
    const std::vector<uint8_t> base = good;
    { std::vector<uint8_t> b = base; b[0] ^= 0xFF; expect_reject("bad magic", b, mhash, ebytes); }
    { std::vector<uint8_t> b = base; snap_put_u32(b, 8, 2); expect_reject("version 2", b, mhash, ebytes); }
    { std::vector<uint8_t> b = base; snap_put_u32(b, 12, 95); expect_reject("bad header_bytes", b, mhash, ebytes); }
    { std::vector<uint8_t> b = base; b.resize(b.size() - 1); expect_reject("truncated", b, mhash, ebytes); }
    { std::vector<uint8_t> b = base; b.push_back(0); expect_reject("trailing byte", b, mhash, ebytes); }
    { std::vector<uint8_t> b = base; b.back() ^= 0x01; expect_reject("flipped body byte", b, mhash, ebytes); }
    { std::vector<uint8_t> b = base; b.resize(40); expect_reject("truncated header", b, mhash, ebytes); }
    expect_reject("wrong manifest_hash", base, mhash ^ 1, ebytes);
    expect_reject("wrong experts_bytes", base, mhash, ebytes ^ 1);
    { std::vector<uint8_t> b = base; snap_put_u64(b, 32, snap_u64(b, 32) + 16384); expect_reject("wrong slot_bytes", b, mhash, ebytes); }
    { std::vector<uint8_t> b = base; snap_put_u64(b, 40, snap_u64(b, 40) + 1); expect_reject("wrong capacity_bytes", b, mhash, ebytes); }
    { std::vector<uint8_t> b = base; snap_put_u32(b, 52, n_slots + 1); b.resize(96 + 16 * (n_slots + 1), 0); expect_reject("n_entries > n_slots", b, mhash, ebytes); }
    // Body mutations with a recomputed body FNV so record validation is reached.
    auto with_fnv = [](std::vector<uint8_t>& b) { snap_put_u64(b, 64, snap_fnv(b.data() + 96, b.size() - 96)); };
    { std::vector<uint8_t> b = base; snap_put_u32(b, 96 + 16, snap_u32(b, 96)); with_fnv(b); expect_reject("duplicate slot", b, mhash, ebytes); }
    { std::vector<uint8_t> b = base; std::memcpy(b.data() + 96 + 16 + 4, b.data() + 96 + 4, 4); with_fnv(b); expect_reject("duplicate key", b, mhash, ebytes); }
    { std::vector<uint8_t> b = base; b[96 + 4] = 0xFF; b[96 + 5] = 0xFF; with_fnv(b); expect_reject("unknown layer/expert", b, mhash, ebytes); }
    { std::vector<uint8_t> b = base; b[96 + 12] |= 0x10; with_fnv(b); expect_reject("unknown flag bit", b, mhash, ebytes); }
    { std::vector<uint8_t> b = base; snap_put_u32(b, 96, n_slots); with_fnv(b); expect_reject("record slot out of range", b, mhash, ebytes); }

    // Corrupt a discarded cold record and recompute the checksum. Even a zero
    // restore must validate the entire body before submitting any reads.
    {
        auto b = base;
        b[96 + 12] |= 0x10;
        with_fnv(b);
        CHECK(write_bytes(path, b));
        for (int pct : {0, 25, 50}) {
            auto reader = std::make_shared<CountingReader>(g_synth);
            ExpertArena cold(cfg_slots(s, 16), resolver(s), reader);
            auto res = cold.restore_snapshot(path, mhash, ebytes, reader, true, pct);
            CHECK(!res.ok && res.error == "unknown flag bits" && reader->reads == 0);
            CHECK(cold.used_slots() == 0 && cold.check_invariants().empty());
        }
    }

    // Missing file: silent cold start.
    std::remove(path.c_str());
    auto cr = std::make_shared<CountingReader>(g_synth);
    ExpertArena a(cfg_slots(s, 16), resolver(s), cr);
    ArenaRestoreResult rr = a.restore_snapshot(path, mhash, ebytes, cr, true, 100);
    CHECK(!rr.ok && rr.missing && a.used_slots() == 0);
    CHECK(bytes_match(s, 1, 0, a.fetch(1, 0)) && a.stats().misses == 1 && a.stats().warm_failed == 0);
}

static void test_arena_snapshot_budget() {
    const Synth& s = *g_s;
    const std::string path = g_synth + ".budget.bin";
    const uint64_t mhash = 0xABCDEF0123456789ull, ebytes = 12345;
    std::remove(path.c_str());
    std::vector<std::pair<int, int>> keys;
    for (int e = 0; e < 24; ++e) keys.push_back({1, e});
    for (int e = 0; e < 8; ++e) keys.push_back({5, e});
    {
        ExpertArena a(cfg_slots(s, 32), resolver(s), std::make_shared<PreadReader>(g_synth));
        for (auto [l, e] : keys) CHECK(a.fetch(l, e) != nullptr);
        a.wait_idle();
        CHECK(a.save_snapshot(path, mhash, ebytes));
    }
    {
        auto reader = std::make_shared<CountingReader>(g_synth);
        ExpertArena b(cfg_slots(s, 32), resolver(s), reader);
        const auto rr = b.restore_snapshot(path, mhash, ebytes, reader);
        b.wait_restore();
        CHECK(rr.ok && rr.entries == 16 && reader->reads == 16);
        const std::vector<std::pair<int, int>> expected(keys.end() - 16, keys.end());
        CHECK(b.lru_order() == expected);
    }
    // Cap saved entries before clamping to the actual arena. Cold slots remain
    // available to demand reads. Validate accounting and truncation rounding.
    struct Case { int pct, capacity, keep; };
    for (const Case x : {Case{0, 32, 0}, {25, 64, 8}, {33, 32, 10}, {50, 32, 16},
                         {75, 32, 24}, {100, 32, 32}, {50, 12, 12}, {25, 16, 8}}) {
        auto reader = std::make_shared<CountingReader>(g_synth);
        ExpertArena b(cfg_slots(s, x.capacity), resolver(s), reader);
        const auto rr = b.restore_snapshot(path, mhash, ebytes, reader, true, x.pct);
        b.wait_restore();
        const std::vector<std::pair<int, int>> expected(keys.end() - x.keep, keys.end());
        CHECK(rr.ok && rr.entries == uint32_t(x.keep) && reader->reads == x.keep);
        CHECK(b.lru_order() == expected && b.slot_count() == size_t(x.capacity));
        const auto st = b.stats();
        CHECK(st.warm_bytes == rr.bytes && st.warm_bytes == reader->bytes && st.warm_restored == rr.entries);
        CHECK(st.warm_failed == 0 && st.bytes_read == 0 && st.misses == 0 && st.prefetch_issued == 0);
        if (x.keep < x.capacity) {
            CHECK(b.fetch(1, 0) != nullptr);
            CHECK(b.stats().misses == 1 && b.stats().evictions == 0);
        }
        CHECK(b.check_invariants().empty() && b.pinned_slots() == 0);
    }
    // An unsuccessful MRU read frees its slot and is retried by demand.
    {
        struct FailFirst final : CountingReader {
            using CountingReader::CountingReader;
            bool first = true;
            bool read(uint64_t off, uint64_t n, uint8_t* dst) override {
                if (!first) return CountingReader::read(off, n, dst);
                first = false;
                return false;
            }
        };
        auto reader = std::make_shared<FailFirst>(g_synth);
        ExpertArena b(cfg_slots(s, 32), resolver(s), reader);
        for (int pct : {-1, 101}) CHECK(!b.restore_snapshot(path, mhash, ebytes, reader, true, pct).ok);
        const auto rr = b.restore_snapshot(path, mhash, ebytes, reader, true, 25);
        b.wait_restore();
        const auto st = b.stats();
        CHECK(rr.ok && rr.entries == 8 && st.warm_failed == 1 && st.warm_restored == 8);
        CHECK(st.warm_bytes == reader->bytes && rr.bytes == reader->bytes + s.spans.at(keys.back()).n);
        CHECK(st.bytes_read == 0 && b.used_slots() == 7 && !b.resident(5, 7));
        CHECK(bytes_match(s, 5, 7, b.fetch(5, 7)));
        CHECK(b.used_slots() == 8 && b.stats().misses == 1 && b.check_invariants().empty());
    }
    // Into 16 slots: keep the MRU 16 (body tail), in the same LRU order.
    std::vector<std::pair<int, int>> tail(keys.end() - 16, keys.end());
    {
        auto cr = std::make_shared<CountingReader>(g_synth);
        ExpertArena b(cfg_slots(s, 16), resolver(s), cr);
        ArenaRestoreResult rr = b.restore_snapshot(path, mhash, ebytes, cr, true, 100);
        CHECK(rr.ok && rr.entries == 16);
        b.wait_restore();
        CHECK(b.used_slots() == 16 && b.lru_order() == tail);
        CHECK(b.check_invariants().empty() && b.pinned_slots() == 0);
        for (size_t i = 0; i < keys.size() - 16; ++i)
            CHECK(!b.resident(keys[i].first, keys[i].second));
        for (auto [l, e] : tail) CHECK(b.resident(l, e));
        const auto before = b.stats();
        CHECK(bytes_match(s, keys[0].first, keys[0].second, b.fetch(keys[0].first, keys[0].second)));
        CHECK(b.stats().misses == before.misses + 1);
    }
    // Into 64 slots: all 32 restored, 32 free.
    {
        auto cr = std::make_shared<CountingReader>(g_synth);
        ExpertArena c(cfg_slots(s, 64), resolver(s), cr);
        ArenaRestoreResult rr = c.restore_snapshot(path, mhash, ebytes, cr, true, 100);
        CHECK(rr.ok && rr.entries == 32);
        c.wait_restore();
        CHECK(c.used_slots() == 32 && c.slot_count() == 64 && c.lru_order() == keys);
        CHECK(c.stats().bytes_read == 0 && c.stats().misses == 0);
        for (auto [l, e] : keys) CHECK(c.fetch(l, e) != nullptr);
        CHECK(c.stats().hits == 32 && c.stats().misses == 0);
        CHECK(c.check_invariants().empty());
    }
    // Eviction with restore: 16 restored + 17 new fetches -> victim is the LRU end, no exhaustion.
    {
        auto cr = std::make_shared<CountingReader>(g_synth);
        ExpertArena d(cfg_slots(s, 16), resolver(s), cr);
        CHECK(d.restore_snapshot(path, mhash, ebytes, cr, true, 100).ok);
        d.wait_restore();
        CHECK(d.lru_order() == tail);
        const std::pair<int, int> victim0 = tail.front();
        std::vector<std::pair<int, int>> fresh;
        for (int e = 0; e < 17; ++e) fresh.push_back({9, e});
        for (size_t i = 0; i < fresh.size(); ++i) {
            const auto [l, e] = fresh[i];
            CHECK(bytes_match(s, l, e, d.fetch(l, e)));
            if (i == 0) {
                CHECK(!d.resident(victim0.first, victim0.second));
                CHECK(d.stats().evictions == 1);
            }
        }
        CHECK(d.stats().exhausted == 0);
        CHECK(d.pinned_slots() == 0 && d.check_invariants().empty());
        for (int e = 1; e < 17; ++e) CHECK(d.resident(9, e));
        CHECK(!d.resident(9, 0));  // the 17th fetch evicted the 1st fresh fetch (plain LRU)
    }
    std::remove(path.c_str());
}

static void test_arena_snapshot_atomic() {
    const Synth& s = *g_s;
    const std::string dir = g_synth + ".atomicdir";
    const std::string path = dir + "/snap.bin";
    ::mkdir(dir.c_str(), 0700);
    ::unlink(path.c_str());
    ::unlink((path + ".tmp." + std::to_string(static_cast<long long>(::getpid()))).c_str());
    auto rd = std::make_shared<PreadReader>(g_synth);
    ExpertArena a(cfg_slots(s, 8), resolver(s), rd);
    a.fetch(1, 0);
    a.fetch(1, 1);
    a.wait_idle();
    CHECK(a.save_snapshot(path, 42, 7));
    const std::vector<uint8_t> v1 = read_bytes(path);
    CHECK(!v1.empty());
    a.fetch(1, 2);
    a.wait_idle();
    CHECK(a.save_snapshot(path, 42, 7));
    const std::vector<uint8_t> v2 = read_bytes(path);
    CHECK(v2.size() > v1.size());
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
    CHECK(::access(tmp.c_str(), F_OK) != 0);  // no .tmp left after a clean save
    if (::geteuid() != 0) {
        CHECK(::chmod(dir.c_str(), 0500) == 0);
        a.fetch(1, 3);
        a.wait_idle();
        std::string err;
        CHECK(!a.save_snapshot(path, 42, 7, &err));
        CHECK(!err.empty());
        CHECK(read_bytes(path) == v2);            // previous snapshot intact
        CHECK(::access(tmp.c_str(), F_OK) != 0);
        CHECK(::chmod(dir.c_str(), 0700) == 0);
        std::printf("      failing write in read-only dir: old snapshot intact (%zu B), error: %s\n", v2.size(), err.c_str());
    }
    CHECK(a.save_snapshot(path, 42, 7));          // clean save replaces it
    CHECK(read_bytes(path).size() == 96 + 16 * 4);
}

// perf-arena-automax: snapshot geometry at the slot counts of 22..38 GiB arenas (real slot =
// 3,342,336 B = 204 pages -> 321.25 slots/GiB). Tiny 64 B slots stand in for the real spans so
// the test allocates < 1 MB: 12,207 slots (38 GiB) -> 96 + 16 x 12,207 = 195,408 B, and the restore
// into a 7,067-slot (22 GiB) arena truncates to its capacity, MRU kept.
struct ZeroReader : ExpertReader {
    bool read(uint64_t, uint64_t n, uint8_t* dst) override {
        std::memset(dst, 0, size_t(n));
        return true;
    }
};
static void test_arena_snapshot_large_slot_counts() {
    constexpr uint64_t kRealSlot = 3342336;   // 204 x 16 KiB
    CHECK(kRealSlot % 16384 == 0);
    const struct { int gib; uint32_t slots; uint64_t file; } rows[] = {
        {22, 7067, 113168}, {24, 7710, 123456}, {30, 9637, 154288}, {32, 10280, 164576},
        {36, 11565, 185136}, {38, 12207, 195408}};
    for (const auto& r : rows) {
        CHECK(uint32_t((uint64_t(r.gib) << 30) / kRealSlot) == r.slots);
        CHECK(96 + 16 * uint64_t(r.slots) == r.file);
    }
    CHECK((uint64_t(38) << 30) / kRealSlot < 14848);   // 38 GiB still holds fewer than all 14,848 spans
    const int kLayers = 29, kExperts = 512;
    SpanResolver res = [](int l, int e, ExpertRange* out) {
        if (l < 0 || l >= kLayers || e < 0 || e >= kExperts) return false;
        out->off = uint64_t(l * kExperts + e) * 64;
        out->n = 64;
        return true;
    };
    auto rd = std::make_shared<ZeroReader>();
    auto make = [&](uint32_t n_slots) {
        ArenaConfig c;
        c.slot_bytes = 64;
        c.slot_align = 64;
        c.budget_bytes = uint64_t(n_slots) * 64;
        for (int l = 0; l < kLayers; ++l) c.moe_layers.push_back(l);
        return std::make_unique<ExpertArena>(c, res, rd);
    };
    const std::string path = g_synth + ".snapshot_large.bin";
    std::remove(path.c_str());
    auto big = make(12207);
    CHECK(big->slot_count() == 12207);
    int n = 0;
    for (int l = 0; l < kLayers && n < 12207; ++l)
        for (int e = 0; e < kExperts && n < 12207; ++e, ++n) CHECK(big->fetch(l, e) != nullptr);
    big->wait_idle();
    CHECK(big->used_slots() == 12207 && big->stats().evictions == 0);
    std::string err;
    CHECK(big->save_snapshot(path, 7, 14848ull * 64, &err) && err.empty());
    CHECK(read_bytes(path).size() == 195408);
    // same geometry: everything comes back
    auto same = make(12207);
    ArenaRestoreResult rr = same->restore_snapshot(path, 7, 14848ull * 64, rd, true, 100);
    same->wait_restore();
    CHECK(rr.ok && rr.entries == 12207 && same->used_slots() == 12207);
    // 22 GiB geometry: truncated to capacity, the most recently used entries kept
    auto small = make(7067);
    rr = small->restore_snapshot(path, 7, 14848ull * 64, rd, true, 100);
    small->wait_restore();
    CHECK(rr.ok && rr.entries == 7067 && small->used_slots() == 7067);
    CHECK(small->resident((12207 - 1) / kExperts, (12207 - 1) % kExperts));   // the last fetch (MRU) survived
    CHECK(!small->resident(0, 0));                                 // the first (LRU) did not
    CHECK(small->check_invariants().empty());
    std::remove(path.c_str());
}

// =============================== arena policy: SLRU ==============================
// (REPORT-perf-arena-slru.md) Segmented LRU: probation -> protected on the second demand use;
// victims from the probation tail first. Pure IO scheduling: pointers/bytes are the same.

static ArenaConfig cfg_slru(const Synth& s, int n_slots, double prot) {
    ArenaConfig c = cfg_slots(s, n_slots);
    c.policy = ArenaPolicy::Slru;
    c.slru_protected = prot;
    return c;
}

static void test_slru_config() {
    const Synth& s = *g_s;
    ArenaPolicy p = ArenaPolicy::Slru;
    CHECK(parse_arena_policy("lru", &p) && p == ArenaPolicy::Lru);
    CHECK(parse_arena_policy("slru", &p) && p == ArenaPolicy::Slru);
    CHECK(!parse_arena_policy("arc", &p) && !parse_arena_policy("", &p) && p == ArenaPolicy::Slru);
    CHECK(std::string(arena_policy_name(ArenaPolicy::Lru)) == "lru" && std::string(arena_policy_name(ArenaPolicy::Slru)) == "slru");
    CHECK(ArenaConfig{}.policy == ArenaPolicy::Lru);   // the default stays LRU
    for (double bad : {0.0, 1.0, -0.5, 1.5, std::nan("")}) {
        bool threw = false;
        try { ExpertArena a(cfg_slru(s, 8, bad), resolver(s), std::make_shared<PreadReader>(g_synth)); }
        catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
    }
    ExpertArena a(cfg_slru(s, 10, 0.67), resolver(s), std::make_shared<PreadReader>(g_synth));
    CHECK(a.policy() == ArenaPolicy::Slru && a.protected_cap() == 6);
    ExpertArena b(cfg_slru(s, 1, 0.9), resolver(s), std::make_shared<PreadReader>(g_synth));
    CHECK(b.protected_cap() == 0);   // probation keeps >= 1 slot
    CHECK(bytes_match(s, 1, 0, b.fetch(1, 0)) && bytes_match(s, 1, 0, b.fetch(1, 0)) && b.check_invariants().empty());
    ExpertArena c(cfg_slots(s, 10), resolver(s), std::make_shared<PreadReader>(g_synth));
    CHECK(c.policy() == ArenaPolicy::Lru && c.protected_cap() == 0);
}

static void test_slru_promote_evict_order() {
    const Synth& s = *g_s;
    ExpertArena a(cfg_slru(s, 6, 0.5), resolver(s), std::make_shared<PreadReader>(g_synth));   // protected cap 3
    CHECK(a.protected_cap() == 3);
    for (int e = 0; e < 4; ++e) CHECK(bytes_match(s, 1, e, a.fetch(1, e)));   // 4 misses -> probation
    for (int e = 0; e < 4; ++e) CHECK(a.segment(1, e) == 0);
    CHECK(a.segment(1, 9) == -1 && a.protected_slots() == 0);
    a.fetch(1, 0);                       // second use -> protected
    a.fetch(1, 1);
    CHECK(a.segment(1, 0) == 1 && a.segment(1, 1) == 1 && a.protected_slots() == 2);
    CHECK(a.stats().seg_promotions == 2 && a.stats().hits == 2 && a.stats().misses == 4);
    a.fetch(1, 4);
    a.fetch(1, 5);                       // full: probation e2 e3 e4 e5 (LRU->MRU), protected e0 e1
    using P = std::pair<int, int>;
    CHECK(a.lru_order() == (std::vector<P>{{1, 2}, {1, 3}, {1, 4}, {1, 5}, {1, 0}, {1, 1}}));
    a.fetch(1, 6);                       // victim = probation tail e2, not the older protected e0
    CHECK(!a.resident(1, 2) && a.resident(1, 0) && a.resident(1, 1) && a.stats().evictions == 1);
    // Plain LRU on the same sequence evicts e2 too, but at the next miss takes e0 (oldest):
    ExpertArena l(cfg_slots(s, 6), resolver(s), std::make_shared<PreadReader>(g_synth));
    for (int e : {0, 1, 2, 3, 0, 1, 4, 5, 6, 7}) l.fetch(1, e);
    a.fetch(1, 7);
    CHECK(!l.resident(1, 3) && !a.resident(1, 3));          // both: e3
    l.fetch(1, 8);
    a.fetch(1, 8);
    CHECK(!l.resident(1, 0) && a.resident(1, 0));           // LRU drops protected-worthy e0; SLRU keeps it
    CHECK(l.protected_slots() == 0 && l.segment(1, 1) == 0 && l.stats().seg_promotions == 0);
    // Protected overflow: promote e4.. until over cap 3 -> protected LRU tail demoted to probation MRU
    a.fetch(1, 6);                       // e6 second use -> protected {e0,e1,e6}
    CHECK(a.protected_slots() == 3 && a.stats().seg_demotions == 0);
    a.fetch(1, 7);                       // e7 second use -> over cap: e0 (protected LRU) demoted
    CHECK(a.protected_slots() == 3 && a.stats().seg_demotions == 1 && a.segment(1, 0) == 0);
    CHECK(a.lru_order().back() == P(1, 7));                 // newest protected MRU
    a.fetch(1, 0);                       // a demoted slot keeps its use: one more use re-promotes
    CHECK(a.segment(1, 0) == 1 && a.stats().seg_demotions == 2 && a.check_invariants().empty());
}

static void test_slru_scan_resistance() {
    // A hot set used twice, then a one-pass scan of 40 cold experts through 8 slots: SLRU keeps
    // the hot set (protected), LRU loses all of it. Same pointers/bytes either way.
    const Synth& s = *g_s;
    auto run = [&](ArenaConfig c) {
        ExpertArena a(c, resolver(s), std::make_shared<PreadReader>(g_synth));
        for (int rep = 0; rep < 2; ++rep)
            for (int e = 0; e < 4; ++e) CHECK(bytes_match(s, 9, e, a.fetch(9, e)));
        for (int l : {1, 5})
            for (int e = 0; e < 20; ++e) CHECK(bytes_match(s, l, e, a.fetch(l, e)));
        const uint64_t m0 = a.stats().misses;
        for (int e = 0; e < 4; ++e) CHECK(bytes_match(s, 9, e, a.fetch(9, e)));
        CHECK(a.check_invariants().empty());
        return a.stats().misses - m0;
    };
    const uint64_t lru = run(cfg_slots(s, 8)), slru = run(cfg_slru(s, 8, 0.5));
    CHECK(lru == 4 && slru == 0);
    std::printf("       hot 4 x2, scan 40 cold through 8 slots: hot re-misses LRU %llu, SLRU %llu\n",
                (unsigned long long)lru, (unsigned long long)slru);
}

static void test_slru_pins_holds_loading() {
    const Synth& s = *g_s;
    {   // pinned probation slots are skipped; then the protected tail; all pinned -> exhausted
        ExpertArena a(cfg_slru(s, 4, 0.5), resolver(s), std::make_shared<PreadReader>(g_synth));
        a.fetch(5, 0);
        a.fetch(5, 0);                                 // e0 protected
        a.fetch(5, 1, true);
        a.fetch(5, 2, true);
        a.fetch(5, 3, true);                           // probation fully pinned
        CHECK(a.fetch(5, 4) != nullptr);               // victim: protected e0 (probation all pinned)
        CHECK(!a.resident(5, 0) && a.resident(5, 1) && a.resident(5, 2) && a.resident(5, 3));
        CHECK(a.fetch(5, 4, true) != nullptr);         // e4 (protected now) pinned too
        CHECK(a.fetch(5, 5) == nullptr && a.stats().exhausted == 1);
        a.release(5, 2);
        CHECK(bytes_match(s, 5, 5, a.fetch(5, 5)) && !a.resident(5, 2));
        a.release_all();
        CHECK(a.pinned_slots() == 0 && a.check_invariants().empty());
    }
    {   // in-flight (Loading) slots and wave holds are never victims, in either segment
        auto gr = std::make_shared<GatedReader>(g_synth);
        ExpertArena a(cfg_slru(s, 4, 0.5), resolver(s), gr);
        ExpertWave w;
        std::vector<const uint8_t*> ptrs;
        a.wave_begin(1, {0, 1}, w);                    // 2 misses in flight
        CHECK(gr->pending() == 2);
        gr->fire_all();
        CHECK(a.wave_finish(w, ptrs));
        for (int e : w.ids) a.release(1, e);
        a.wave_begin(1, {0, 1}, w);                    // second use: both promoted, held
        CHECK(a.segment(1, 0) == 1 && a.segment(1, 1) == 1 && w.misses == 0);
        CHECK(a.prefetch(5, {0, 1}) == 2);             // probation: 2 Loading prefetches
        CHECK(a.prefetch(5, {2}) == 0 && a.stats().prefetch_skipped == 1);   // everything held / loading
        CHECK(a.fetch(9, 0) == nullptr && a.stats().exhausted == 1);
        gr->fire_all();
        CHECK(a.wave_finish(w, ptrs) && bytes_match(s, 1, 0, ptrs[0]) && bytes_match(s, 1, 1, ptrs[1]));
        const uint8_t* p90 = nullptr;                   // now a Ready unheld probation prefetch goes
        std::thread t([&] { p90 = a.fetch(9, 0); });
        while (gr->pending() == 0) std::this_thread::yield();
        gr->fire_all();
        t.join();
        CHECK(bytes_match(s, 9, 0, p90));
        CHECK(a.resident(1, 0) && a.resident(1, 1));   // the held/pinned protected union stayed
        for (int e : w.ids) a.release(1, e);
        CHECK(a.check_invariants().empty() && gr->pending() == 0);
    }
}

static void test_slru_prefetch_demote() {
    const Synth& s = *g_s;
    ArenaConfig c = cfg_slru(s, 5, 0.6);   // protected cap 3
    c.demote_unused_prefetch = true;
    ExpertArena a(c, resolver(s), std::make_shared<PreadReader>(g_synth));
    a.fetch(1, 0);
    a.fetch(1, 0);                          // protected
    a.fetch(1, 1);                          // probation, used once
    CHECK(a.prefetch(5, {0, 1, 2}) == 3);   // probation, not used
    CHECK(a.segment(5, 0) == 0 && a.segment(5, 1) == 0);
    CHECK(a.prefetch(1, {0}) == 0 && a.segment(1, 0) == 1);   // resident protected: stays protected
    a.fetch(5, 0);                          // first use of a prefetched slot: still probation
    CHECK(a.segment(5, 0) == 0 && a.stats().prefetch_hits == 1);
    a.end_layer(5);                         // (5,1) and (5,2) unused -> probation tail
    using P = std::pair<int, int>;
    auto o = a.lru_order();
    CHECK(o.size() == 5 && (o[0] == P(5, 2) || o[0] == P(5, 1)) && (o[1] == P(5, 2) || o[1] == P(5, 1)));
    CHECK(o.back() == P(1, 0) && a.stats().prefetch_wasted == 2);
    a.fetch(9, 0);                          // next miss takes a misprediction, not (1,1)
    CHECK(a.resident(1, 1) && a.resident(5, 0) && (!a.resident(5, 1) || !a.resident(5, 2)));
    a.fetch(5, 0);                          // second use -> promoted
    CHECK(a.segment(5, 0) == 1 && a.check_invariants().empty());
    // request() is not a use either: the first fetch counts the miss and is use 1
    ExpertArena b(cfg_slru(s, 4, 0.5), resolver(s), std::make_shared<PreadReader>(g_synth));
    CHECK(b.request(1, {3}) == 1);
    b.fetch(1, 3);
    CHECK(b.stats().misses == 1 && b.segment(1, 3) == 0);
    b.fetch(1, 3);
    CHECK(b.segment(1, 3) == 1 && b.stats().hits == 1);
}

static void test_slru_snapshot() {
    const Synth& s = *g_s;
    const std::string path = g_synth + ".slru.bin", lpath = g_synth + ".slru_lru.bin";
    const uint64_t mh = 0x5151, eb = 77;
    using P = std::pair<int, int>;
    std::vector<P> order;
    {
        ExpertArena a(cfg_slru(s, 8, 0.5), resolver(s), std::make_shared<PreadReader>(g_synth));   // cap 4
        for (int e = 0; e < 5; ++e) a.fetch(1, e);
        for (int e = 0; e < 3; ++e) a.fetch(1, e);          // e0..e2 protected
        CHECK(a.prefetch(5, {7}) == 1);                       // prefetched-only, probation, unused
        a.wait_idle();
        order = a.lru_order();
        CHECK(order == (std::vector<P>{{1, 3}, {1, 4}, {5, 7}, {1, 0}, {1, 1}, {1, 2}}));
        CHECK(a.save_snapshot(path, mh, eb));
        const std::vector<uint8_t> raw = read_bytes(path);
        CHECK(raw.size() == 96 + 16 * 6);
        if (raw.size() == 96 + 16 * 6) {
            CHECK(raw[96 + 16 * 0 + 13] == 0x82 && raw[96 + 16 * 2 + 13] == 0x80);   // probation used / unused
            CHECK(raw[96 + 16 * 3 + 13] == 0x83 && raw[96 + 16 * 5 + 13] == 0x83);   // protected (+used)
            CHECK((raw[96 + 16 * 2 + 12] & 0x01) == 1);
        }
        // an LRU arena with the same history writes byte 13 = 0 (v1 bytes unchanged)
        ExpertArena l(cfg_slots(s, 8), resolver(s), std::make_shared<PreadReader>(g_synth));
        for (int e = 0; e < 5; ++e) l.fetch(1, e);
        CHECK(l.save_snapshot(lpath, mh, eb));
        const std::vector<uint8_t> lraw = read_bytes(lpath);
        bool zero = lraw.size() == 96 + 16 * 5;
        for (size_t i = 0; zero && i < 5; ++i) zero = lraw[96 + 16 * i + 13] == 0;
        CHECK(zero);
    }
    {
        auto cr = std::make_shared<CountingReader>(g_synth);
        ExpertArena b(cfg_slru(s, 8, 0.5), resolver(s), cr);
        CHECK(b.restore_snapshot(path, mh, eb, cr, true, 50).ok);
        b.wait_restore();
        CHECK(b.lru_order() == std::vector<P>(order.end() - 3, order.end()));
        CHECK(b.protected_slots() == 3 && b.check_invariants().empty());
    }
    {   // SLRU -> SLRU: same segments, same eviction order, same promotion state
        auto cr = std::make_shared<CountingReader>(g_synth);
        ExpertArena b(cfg_slru(s, 8, 0.5), resolver(s), cr);
        CHECK(b.restore_snapshot(path, mh, eb, cr, true, 100).ok);
        b.wait_restore();
        CHECK(b.lru_order() == order && b.protected_slots() == 3 && b.check_invariants().empty());
        CHECK(b.segment(1, 0) == 1 && b.segment(1, 3) == 0 && b.segment(5, 7) == 0);
        b.fetch(1, 3);                     // used before the save -> promoted now
        CHECK(b.segment(1, 3) == 1);
        b.fetch(5, 7);                     // prefetched-only -> first use, stays on probation
        CHECK(b.segment(5, 7) == 0 && b.stats().prefetch_hits == 1 && b.stats().misses == 0);
        CHECK(b.save_snapshot(path + ".2", mh, eb));
    }
    {   // SLRU snapshot -> LRU arena: one list in the saved eviction order
        auto cr = std::make_shared<CountingReader>(g_synth);
        ExpertArena c(cfg_slots(s, 8), resolver(s), cr);
        CHECK(c.restore_snapshot(path, mh, eb, cr, true, 100).ok);
        c.wait_restore();
        CHECK(c.lru_order() == order && c.protected_slots() == 0 && c.check_invariants().empty());
    }
    {   // legacy / LRU snapshot -> SLRU: probation; used unless prefetched-only
        auto cr = std::make_shared<CountingReader>(g_synth);
        ExpertArena d(cfg_slru(s, 8, 0.5), resolver(s), cr);
        CHECK(d.restore_snapshot(lpath, mh, eb, cr, true, 100).ok);
        d.wait_restore();
        CHECK(d.protected_slots() == 0 && d.check_invariants().empty());
        d.fetch(1, 0);
        CHECK(d.segment(1, 0) == 1);       // counted as used once before the save
    }
    {   // into a smaller SLRU arena: MRU-truncated, protected rebalanced under the smaller cap
        auto cr = std::make_shared<CountingReader>(g_synth);
        ExpertArena e(cfg_slru(s, 4, 0.5), resolver(s), cr);   // cap 2
        ArenaRestoreResult rr = e.restore_snapshot(path, mh, eb, cr, true, 100);
        CHECK(rr.ok && rr.entries == 4);
        e.wait_restore();
        CHECK(e.protected_slots() == 2 && e.check_invariants().empty());
        CHECK(e.lru_order() == (std::vector<P>{{5, 7}, {1, 0}, {1, 1}, {1, 2}}));   // (1,0) demoted to probation MRU
        CHECK(e.segment(1, 0) == 0 && e.stats().seg_demotions == 0);
    }
    std::remove(path.c_str());
    std::remove((path + ".2").c_str());
    std::remove(lpath.c_str());
}

// Random op mix (fetch / pin / try_fetch / prefetch / request / waves / end_layer / release_all) on a
// synchronous reader: deterministic. Same seed -> identical counters and eviction order; every
// returned pointer holds the exact file bytes; invariants after every op.
static std::tuple<ArenaStats, std::vector<std::pair<int, int>>, int, int> slru_fuzz(ArenaConfig c, uint64_t seed,
                                                                                    std::shared_ptr<ExpertReader> rd) {
    const Synth& s = *g_s;
    ExpertArena a(c, resolver(s), std::move(rd));
    std::mt19937_64 rng(seed);
    int bad_bytes = 0, broken = 0;
    std::vector<std::pair<int, int>> pins;
    for (int it = 0; it < 3000; ++it) {
        const int L = s.layers[rng() % 3];
        const int e = int(rng() % uint64_t(s.experts));
        switch (rng() % 8) {
        case 0: case 1: {
            const bool pin = rng() % 4 == 0;
            const uint8_t* p = a.fetch(L, e, pin);
            if (p && !bytes_match(s, L, e, p)) ++bad_bytes;
            if (p && pin) pins.push_back({L, e});
            break;
        }
        case 2: {
            const uint8_t* p = a.try_fetch(L, e);
            if (p && !bytes_match(s, L, e, p)) ++bad_bytes;
            break;
        }
        case 3: a.prefetch(L, {e, (e + 3) % s.experts, (e + 7) % s.experts}); break;
        case 4: a.request(L, {e, (e + 1) % s.experts}); break;
        case 5: {
            ExpertWave w;
            std::vector<int> ids;
            for (int k = 0; k < 5; ++k) ids.push_back((e + 5 * k) % s.experts);
            a.wave_begin(L, ids, w);
            std::vector<const uint8_t*> ptrs;
            if (a.wave_finish(w, ptrs))
                for (size_t k = 0; k < w.ids.size(); ++k) {
                    if (!bytes_match(s, L, w.ids[k], ptrs[k])) ++bad_bytes;
                    a.release(L, w.ids[k]);
                }
            break;
        }
        case 6: a.end_layer(L); break;
        default:
            if (!pins.empty() && rng() % 2) {
                a.release(pins.back().first, pins.back().second);
                pins.pop_back();
            } else if (rng() % 16 == 0) {
                a.release_all();
                pins.clear();
            }
        }
        if (!a.check_invariants().empty()) ++broken;
    }
    a.wait_idle();
    return {a.stats(), a.lru_order(), bad_bytes, broken};
}

static void test_slru_fuzz_determinism() {
    const Synth& s = *g_s;
    for (bool demote : {false, true})
        for (double prot : {0.25, 0.5, 0.8}) {
            ArenaConfig c = cfg_slru(s, 12, prot);
            c.demote_unused_prefetch = demote;
            auto [st1, o1, b1, k1] = slru_fuzz(c, 42, std::make_shared<PreadReader>(g_synth));
            auto [st2, o2, b2, k2] = slru_fuzz(c, 42, std::make_shared<PreadReader>(g_synth));
            CHECK(b1 == 0 && k1 == 0 && b2 == 0 && k2 == 0);
            CHECK(o1 == o2 && st1.misses == st2.misses && st1.hits == st2.hits && st1.evictions == st2.evictions);
            CHECK(st1.seg_promotions == st2.seg_promotions && st1.seg_demotions == st2.seg_demotions);
            CHECK(st1.prefetch_wasted == st2.prefetch_wasted && st1.exhausted == st2.exhausted);
            CHECK(st1.seg_promotions > 0 && st1.io_errors == 0);
        }
    // async reader (3 IO threads): not deterministic, but bytes / invariants must hold
    auto [st, o, b, k] = slru_fuzz(cfg_slru(s, 12, 0.5), 7, std::make_shared<ThreadedPreadReader>(g_synth, 3));
    CHECK(b == 0 && k == 0 && st.io_errors == 0);
    // LRU on the same op stream never touches the protected machinery
    auto [lst, lo, lb, lk] = slru_fuzz(cfg_slots(s, 12), 42, std::make_shared<PreadReader>(g_synth));
    CHECK(lb == 0 && lk == 0 && lst.seg_promotions == 0 && lst.seg_demotions == 0);
    std::printf("       3000-op fuzz x6 configs (+async, +lru): bad bytes 0, invariant breaks 0, same-seed runs identical\n");
    (void)o; (void)lo;
}

static void test_arena_trace_replay() {
    // A recorded trace (ArenaConfig::trace_path) replayed through a fresh arena with the same
    // config reproduces every counter and the final eviction order: the offline simulator
    // (tools/arena_policy_sim) measures exactly what the engine's arena would do.
    const Synth& s = *g_s;
    const std::string tpath = g_synth + ".trace.bin";
    for (ArenaPolicy pol : {ArenaPolicy::Lru, ArenaPolicy::Slru}) {
        ArenaConfig c = pol == ArenaPolicy::Slru ? cfg_slru(s, 20, 0.6) : cfg_slots(s, 20);
        c.demote_unused_prefetch = true;
        ArenaConfig rec = c;
        rec.trace_path = tpath;
        std::mt19937_64 rng(11);
        ArenaStats st0;
        std::vector<std::pair<int, int>> o0;
        {
            ExpertArena a(rec, resolver(s), std::make_shared<PreadReader>(g_synth));
            std::vector<int> prev;
            int prev_layer = 0;
            for (int tok = 0; tok < 40; ++tok)          // model.cpp's waves path, 3 MoE layers
                for (size_t li = 0; li < s.layers.size(); ++li) {
                    const int L = s.layers[li];
                    for (int e : prev) a.release(prev_layer, e);
                    std::set<int> u;
                    while (u.size() < 6) u.insert(int(rng() % 12 + (rng() % 4 == 0 ? 12 : 0)));
                    const std::vector<int> ids(u.begin(), u.end());
                    ExpertWave w;
                    a.wave_begin(L, ids, w);
                    if (li + 1 < s.layers.size()) a.prefetch(s.layers[li + 1], {int(rng() % 24), int(rng() % 24)});
                    std::vector<const uint8_t*> ptrs;
                    CHECK(a.wave_finish(w, ptrs));
                    a.end_layer(L);
                    prev = w.ids;
                    prev_layer = L;
                }
            a.fetch(1, 3, true);
            a.try_fetch(5, 4);
            a.request(9, {1, 2});
            a.release_all();
            st0 = a.stats();
            o0 = a.lru_order();
        }
        uint32_t ns = 0;
        const std::vector<arena_replay::Rec> recs = arena_replay::load_trace(tpath, &ns);
        CHECK(ns == 20 && !recs.empty() && recs.front().op == arena_trace::WaveBegin);
        ExpertArena b(c, resolver(s), std::make_shared<PreadReader>(g_synth));
        const arena_replay::Result r = arena_replay::replay(recs, b);
        const ArenaStats& st1 = r.marks.back();
        CHECK(r.extra_pins_dropped == 0);
        CHECK(st1.misses == st0.misses && st1.hits == st0.hits && st1.evictions == st0.evictions);
        CHECK(st1.prefetch_issued == st0.prefetch_issued && st1.prefetch_wasted == st0.prefetch_wasted);
        CHECK(st1.prefetch_hits == st0.prefetch_hits && st1.demand_issued == st0.demand_issued && st1.waves == st0.waves);
        CHECK(st1.seg_promotions == st0.seg_promotions && st1.seg_demotions == st0.seg_demotions);
        CHECK(b.lru_order() == o0 && b.check_invariants().empty());
        if (pol == ArenaPolicy::Slru) CHECK(st0.seg_promotions > 0);
        std::printf("       %s: %zu records replayed; misses %llu hits %llu evictions %llu promotions %llu -- identical\n",
                    arena_policy_name(pol), recs.size(), (unsigned long long)st1.misses, (unsigned long long)st1.hits,
                    (unsigned long long)st1.evictions, (unsigned long long)st1.seg_promotions);
    }
    // header + a cut-short file replays up to the last complete record
    {
        std::vector<uint8_t> raw = read_bytes(tpath);
        CHECK(raw.size() >= 32 && std::memcmp(raw.data(), "NEMOAT01", 8) == 0 && snap_u32(raw, 8) == 1);
        CHECK(snap_u32(raw, 24) == uint32_t(ArenaPolicy::Slru) && snap_u64(raw, 16) == 16384);
        raw.resize(raw.size() - 3);
        CHECK(write_bytes(tpath, raw));
        CHECK(arena_replay::load_trace(tpath, nullptr).size() == (raw.size() - 32) / 8);
    }
    bool threw = false;
    try {
        ArenaConfig c = cfg_slots(s, 4);
        c.trace_path = "/nonexistent-dir/x/trace.bin";
        ExpertArena a(c, resolver(s), std::make_shared<PreadReader>(g_synth));
    } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
    std::remove(tpath.c_str());
}

// Block prefill (EngineConfig::prefill_block): scan_layer(cur, uses) makes misses evict what the
// layer-by-layer scan needs LAST: experts of `cur` outside the block's union, then the layer that
// finished most recently, and so on back; the next layer's experts go last. Inside a layer the
// least-used expert (tokens, over the recent blocks) goes first. end_scan() returns to the policy.
static void test_arena_scan_eviction() {
    const Synth& s = *g_s;
    using Uses = std::vector<std::pair<int, uint32_t>>;
    auto wave = [&](ExpertArena& a, int L, const std::vector<int>& ids) {
        ExpertWave w;
        std::vector<const uint8_t*> ptrs;
        a.wave_begin(L, ids, w);
        CHECK(a.wave_finish(w, ptrs) && ptrs.size() == ids.size());
        for (size_t i = 0; i < ptrs.size(); ++i) CHECK(bytes_match(s, L, w.ids[i], ptrs[i]));
        for (int e : w.ids) a.release(L, e);
    };
    const int L0 = s.layers[0], L1 = s.layers[1], L2 = s.layers[2];
    {
        ExpertArena a(cfg_slots(s, 3), resolver(s), std::make_shared<PreadReader>(g_synth));
        a.scan_layer(L2, Uses{{0, 1}});
        wave(a, L2, {0});
        a.scan_layer(L0, Uses{{0, ExpertArena::kRecentBonus + 3}});
        wave(a, L0, {0});
        a.scan_layer(L1, Uses{{0, 1}, {1, 1}});
        wave(a, L1, {0, 1});
        CHECK(a.resident(L0, 0) && !a.resident(L2, 0));
        // A retention bonus is never a pin.
        a.scan_layer(L1, Uses{{0, 1}, {1, 1}, {2, 1}});
        wave(a, L1, {0, 1, 2});
        CHECK(!a.resident(L0, 0) && a.check_invariants().empty());
    }
    auto fill = [&](ExpertArena& a) {
        a.scan_layer(L0, Uses{{0, 9}, {1, 4}, {2, 1}});
        wave(a, L0, {0, 1, 2});
        a.scan_layer(L1, Uses{{0, 9}, {1, 1}, {2, 4}});
        wave(a, L1, {0, 1, 2});
        a.scan_layer(L2, Uses{{0, 1}, {1, 1}, {2, 1}});
        wave(a, L2, {0, 1, 2});
        CHECK(a.stats().evictions == 0);
    };
    for (ArenaPolicy pol : {ArenaPolicy::Lru, ArenaPolicy::Slru}) {
        ExpertArena a(pol == ArenaPolicy::Slru ? cfg_slru(s, 9, 0.5) : cfg_slots(s, 9), resolver(s),
                      std::make_shared<PreadReader>(g_synth));
        fill(a);
        // next block, L0: 0 is reused, 3 is new -> the least-used non-member of L0 (2, one token) goes
        a.scan_layer(L0, Uses{{0, 5}, {3, 1}});
        wave(a, L0, {0, 3});
        CHECK(!a.resident(L0, 2) && a.resident(L0, 1) && a.resident(L0, 0));
        // L1 needs 4 new experts, all of its old ones still wanted: L0 (just finished) pays, coldest
        // first; L2 (next) keeps everything
        a.scan_layer(L1, Uses{{0, 1}, {1, 1}, {2, 1}, {5, 1}, {6, 1}});
        wave(a, L1, {0, 1, 2, 5, 6});
        CHECK(a.resident(L1, 0) && a.resident(L1, 1) && a.resident(L1, 2));
        CHECK(a.resident(L2, 0) && a.resident(L2, 1) && a.resident(L2, 2));
        CHECK(a.resident(L0, 0) && !a.resident(L0, 1) && !a.resident(L0, 3));   // 0: most used
        // a pinned victim is skipped
        CHECK(a.fetch(L0, 0, true) != nullptr);
        a.scan_layer(L1, Uses{{0, 1}, {1, 1}, {2, 1}, {5, 1}, {6, 1}, {7, 1}});
        wave(a, L1, {0, 1, 2, 5, 6, 7});
        CHECK(a.resident(L0, 0) && a.resident(L1, 7));
        a.release(L0, 0);
        CHECK(a.check_invariants().empty());
    }
    // the same accesses under plain LRU drop L1's / L2's experts just before their turn
    {
        ExpertArena a(cfg_slots(s, 9), resolver(s), std::make_shared<PreadReader>(g_synth));
        fill(a);
        a.end_scan();
        wave(a, L0, {0, 3});
        wave(a, L1, {0, 1, 2, 5, 6});
        CHECK(!a.resident(L2, 0));
    }
    // a wave counts an expert that request() started as a miss, once
    {
        ExpertArena a(cfg_slots(s, 9), resolver(s), std::make_shared<PreadReader>(g_synth));
        CHECK(a.request(L0, {1, 2}) == 2);
        wave(a, L0, {1, 2});
        CHECK(a.stats().misses == 2 && a.stats().hits == 0);
        wave(a, L0, {1, 2});
        CHECK(a.stats().misses == 2 && a.stats().hits == 2);
    }
    // recorded and replayed: same counters, same eviction order
    {
        const std::string tpath = g_synth + ".scan.bin";
        ArenaConfig rec = cfg_slots(s, 9);
        rec.trace_path = tpath;
        ArenaStats st0;
        std::vector<std::pair<int, int>> o0;
        {
            ExpertArena a(rec, resolver(s), std::make_shared<PreadReader>(g_synth));
            fill(a);
            a.scan_layer(L0, Uses{{0, 5}, {3, 1}});
            wave(a, L0, {0, 3});
            a.scan_layer(L1, Uses{{0, 1}, {1, 1}, {5, 1}, {6, 1}});
            wave(a, L1, {0, 1, 5, 6});
            a.end_scan();
            wave(a, L2, {4, 5});
            st0 = a.stats();
            o0 = a.lru_order();
        }
        ExpertArena b(cfg_slots(s, 9), resolver(s), std::make_shared<PreadReader>(g_synth));
        const ArenaStats st1 = arena_replay::replay(arena_replay::load_trace(tpath, nullptr), b).marks.back();
        CHECK(st1.misses == st0.misses && st1.evictions == st0.evictions && b.lru_order() == o0);
        std::remove(tpath.c_str());
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: test_router_arena <router_golden.txt> <synthetic experts file>\n");
        return 2;
    }
    g_golden = argv[1];
    g_synth = argv[2];
    Synth synth = make_synth(g_synth);
    g_s = &synth;
    std::printf("synthetic experts file: %s (%llu bytes, %zu experts)\n", g_synth.c_str(),
                (unsigned long long)synth.file_size, synth.spans.size());

    std::printf("-- router --\n");
    run("bf16 helpers (exact decode, RNE encode, unaligned loads)", test_bf16_helpers);
    run("golden replay vs Python oracle", test_golden_replay);
    run("top-k vs brute force (random rows)", test_brute_force);
    run("bias added in score space (vs logit space)", test_bias_in_score_space);
    run("determinism, tie-break, edge cases", test_determinism_and_edges);
    run("bf16 rounding tolerated", test_bf16_rounding_tolerance);
    std::printf("-- arena --\n");
    run("budget respected, page-aligned slots", test_arena_budget);
    run("miss -> exact file bytes; hit -> same pointer", test_arena_miss_hit);
    run("LRU evicts oldest", test_arena_lru);
    run("pins block eviction; exhaustion", test_arena_pins);
    run("prefetch_next_layer warms next layer (sync)", test_arena_prefetch_sync);
    run("prefetch respects pins, no self-eviction", test_arena_prefetch_guards);
    run("async reader: prefetch + fetch/try_fetch", test_arena_async);
    run("IO errors / unknown / oversize experts", test_arena_io_errors);
    run("decode sim: router+arena, 4 threads, async IO", test_arena_decode_sim);
    run("release_all vs blocked fetch(): gated completion", test_arena_release_all_vs_waiter);
    run("release_all spinner vs 3 fetch threads; invariants", test_arena_release_all_race);
    run("reader: demand before prefetch; promote()", test_reader_priority);
    run("request(): demand warm-up counts misses; guards", test_arena_request_sync);
    run("request(): parallel demand reads, promotion, cap", test_arena_request_async);
    run("end_layer(): unused prefetch demoted to LRU end", test_arena_demote_unused);
    run("prefetch read budget: given order, <= B reads, resident free, trace", test_arena_prefetch_budget);
    run("wave: all misses in flight before any wait; superset re-wave", test_arena_wave_parallel);
    run("wave: resident union held (no self / prefetch eviction)", test_arena_wave_holds_union);
    run("wave: union > arena -> deferred waves; pins respected", test_arena_wave_exhaustion);
    run("wave: unknown / oversize / io error / abort", test_arena_wave_errors);
    run("snapshot: round-trip / header / FNV / LRU / prefetched flag", test_arena_snapshot_roundtrip);
    run("snapshot: corrupt / mismatch / missing -> cold fallback", test_arena_snapshot_corrupt);
    run("snapshot: 22..38 GiB slot counts (12,207 entries, truncating restore)", test_arena_snapshot_large_slot_counts);
    run("snapshot: smaller/larger arena, MRU truncation, eviction", test_arena_snapshot_budget);
    run("snapshot: atomic save, failed write leaves old intact", test_arena_snapshot_atomic);
    std::printf("-- arena policy (slru) --\n");
    run("policy config / validation / default lru", test_slru_config);
    run("slru: probation -> protected, eviction order, overflow", test_slru_promote_evict_order);
    run("slru: scan resistance (hot set survives a cold scan)", test_slru_scan_resistance);
    run("slru: pins / wave holds / loading never evicted", test_slru_pins_holds_loading);
    run("slru: prefetch / request not a use; demote interaction", test_slru_prefetch_demote);
    run("slru: snapshot segments; lru<->slru restore; truncation", test_slru_snapshot);
    run("slru: op fuzz -- determinism, bytes, invariants", test_slru_fuzz_determinism);
    run("trace: record -> replay reproduces every counter", test_arena_trace_replay);
    run("block scan: furthest layer first, least-used expert, replayable", test_arena_scan_eviction);

    std::printf("%d/%d tests passed, %d checks, %d failed checks\n", g_tests - g_tests_failed, g_tests, g_checks,
                g_fail);
    return g_fail ? 1 : 0;
}
