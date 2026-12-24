// Tests for src/core/kvcache.*, src/core/sampler.*, src/core/mtp.*.
// SYNTHETIC DATA ONLY: nothing here opens a weights/safetensors file. The largest
// buffer is a 2-layer x 2-slot x 8192-token KV cache (~17 MB virtual).
//
// usage: test_kvsam            (exit status 0 iff every check passes)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "core/kvcache.hpp"
#include "core/mtp.hpp"
#include "core/sampler.hpp"

using namespace nemo;

static int g_fail = 0, g_checks = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(c)) {                                                               \
            ++g_fail;                                                             \
            std::fprintf(stderr, "  FAIL %s:%d  %s\n", __FILE__, __LINE__, #c);   \
        }                                                                         \
    } while (0)

template <class E, class F>
static bool throws(F fn) {
    try {
        fn();
    } catch (const E&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

static int g_tests = 0, g_tests_failed = 0;
template <class F>
static void run(const char* name, F fn) {
    int f0 = g_fail;
    auto t0 = std::chrono::steady_clock::now();
    try {
        fn();
    } catch (const std::exception& e) {
        ++g_checks;
        ++g_fail;
        std::fprintf(stderr, "  FAIL uncaught exception: %s\n", e.what());
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++g_tests;
    bool ok = g_fail == f0;
    if (!ok) ++g_tests_failed;
    std::printf("[%s] %-62s %9.2f ms\n", ok ? "PASS" : "FAIL", name, ms);
}

// ---- deterministic synthetic bytes ----------------------------------------------------
static uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
static uint64_t rkey(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    return mix(mix(mix(mix(a) ^ b) ^ c) ^ d);
}
static void fill_row(uint8_t* dst, size_t n, uint64_t key) {
    for (size_t i = 0; i < n; i += 8) {
        uint64_t w = mix(key + i);
        std::memcpy(dst + i, &w, std::min<size_t>(8, n - i));
    }
}
// Rows [begin, begin+n) of (plane, layer, slot), row_bytes each.
static std::vector<uint8_t> rows(int plane, int layer, int slot, int64_t begin, int64_t n, size_t rb) {
    std::vector<uint8_t> out(size_t(n) * rb);
    for (int64_t t = 0; t < n; ++t)
        fill_row(out.data() + size_t(t) * rb, rb, rkey(uint64_t(plane), uint64_t(layer), uint64_t(slot), uint64_t(begin + t)));
    return out;
}
static std::vector<float> scales(int layer, int slot, int64_t begin, int64_t n, int heads) {
    std::vector<float> out(size_t(n) * size_t(heads));
    for (size_t i = 0; i < out.size(); ++i)
        out[i] = float(rkey(7, uint64_t(layer), uint64_t(slot), uint64_t(begin) * uint64_t(heads) + i) % 100000) * 1e-4f + 1e-3f;
    return out;
}
static bool aligned(const void* p, size_t a) { return reinterpret_cast<uintptr_t>(p) % a == 0; }

// =============================== KV cache =============================================

static void test_kv_roundtrip(int64_t T) {
    KVCache kv({/*n_layers*/ 2, /*n_slots*/ 2, /*capacity*/ 8192, 1, 256});
    const size_t rb = kv.row_bytes();
    CHECK(rb == 256);
    for (int l = 0; l < 2; ++l)
        for (int s = 0; s < 2; ++s) {
            auto k = rows(0, l, s, 0, T, rb), v = rows(1, l, s, 0, T, rb);
            kv.append(l, s, k.data(), v.data(), T);
        }
    for (int l = 0; l < 2; ++l)
        for (int s = 0; s < 2; ++s) {
            CHECK(kv.length(l, s) == T);
            auto k = rows(0, l, s, 0, T, rb), v = rows(1, l, s, 0, T, rb);
            KVView w = kv.view(l, s, {0, T});
            CHECK(w.n == T && w.begin == 0 && w.row_bytes == rb);
            CHECK(std::memcmp(w.k, k.data(), k.size()) == 0);
            CHECK(std::memcmp(w.v, v.data(), v.size()) == 0);
            // sub-range view addresses rows in place and matches the layer-base contract
            TokenRange r{T / 3, T / 3 + (T + 1) / 2};
            KVView sw = kv.view(l, s, r);
            CHECK(sw.k == kv.k_base(l) + kv.offset(s, r.begin));
            CHECK(sw.v == kv.v_base(l) + kv.offset(s, r.begin));
            CHECK(std::memcmp(sw.k, k.data() + size_t(r.begin) * rb, size_t(r.n()) * rb) == 0);
        }
    CHECK(kv.seq_len(0) == T && kv.seq_len(1) == T);
}

static void test_kv_chunked_prefill() {
    for (int64_t T : {int64_t(1), int64_t(1024), int64_t(8192)}) {
        const int L = 2;
        KVCache one({L, 1, 8192, 1, 256});
        const size_t rb = one.row_bytes();
        std::vector<std::vector<uint8_t>> K(L), V(L);
        for (int l = 0; l < L; ++l) {
            K[size_t(l)] = rows(0, l, 0, 0, T, rb);
            V[size_t(l)] = rows(1, l, 0, 0, T, rb);
            one.append(l, 0, K[size_t(l)].data(), V[size_t(l)].data(), T);
        }
        for (int64_t chunk : {int64_t(1), int64_t(7), int64_t(128), int64_t(1000), int64_t(4096), int64_t(10000)}) {
            if (chunk == 1 && T > 1024) continue;
            auto plan = chunk_ranges(0, T, chunk);
            CHECK(!plan.empty() && plan.front().begin == 0 && plan.back().end == T);
            for (size_t i = 1; i < plan.size(); ++i) CHECK(plan[i].begin == plan[i - 1].end);
            // Forward-pass order: for each chunk, every layer appends its rows.
            // Odd chunks go through reserve() (kernel in-place path), even through append().
            KVCache ch({L, 1, 8192, 1, 256});
            for (size_t ci = 0; ci < plan.size(); ++ci) {
                const TokenRange& r = plan[ci];
                for (int l = 0; l < L; ++l) {
                    const uint8_t* k = K[size_t(l)].data() + size_t(r.begin) * rb;
                    const uint8_t* v = V[size_t(l)].data() + size_t(r.begin) * rb;
                    if (ci % 2) {
                        KVSpan sp = ch.reserve(l, 0, r.n());
                        CHECK(sp.begin == r.begin && sp.n == r.n());
                        std::memcpy(sp.k, k, size_t(r.n()) * rb);
                        std::memcpy(sp.v, v, size_t(r.n()) * rb);
                    } else {
                        ch.append(l, 0, k, v, r.n());
                    }
                    CHECK(ch.length(l, 0) == r.end);
                }
                CHECK(ch.seq_len(0) == r.end);
            }
            for (int l = 0; l < L; ++l) {
                KVView a = one.view(l, 0, {0, T}), b = ch.view(l, 0, {0, T});
                CHECK(std::memcmp(a.k, b.k, size_t(T) * rb) == 0);
                CHECK(std::memcmp(a.v, b.v, size_t(T) * rb) == 0);
            }
        }
    }
}

static void test_kv_slot_isolation() {
    const int L = 2, S = 3;
    const int64_t C = 256;
    KVCache kv({L, S, C, 1, 256});
    const size_t rb = kv.row_bytes();
    // Interleave ragged appends to slots 0 and 1.
    int64_t pos[2] = {0, 0};
    uint64_t r = 1;
    for (int it = 0; it < 40; ++it) {
        int s = it % 2;
        int64_t n = int64_t(mix(r++) % 9);
        n = std::min(n, int64_t(100) - pos[s]);
        for (int l = 0; l < L; ++l) {
            auto k = rows(0, l, s, pos[s], n, rb), v = rows(1, l, s, pos[s], n, rb);
            kv.append(l, s, k.data(), v.data(), n);
        }
        pos[s] += n;
    }
    auto slot_ok = [&](int s, int64_t n) {
        for (int l = 0; l < L; ++l) {
            if (kv.length(l, s) != n) return false;
            auto k = rows(0, l, s, 0, n, rb), v = rows(1, l, s, 0, n, rb);
            KVView w = kv.view(l, s, {0, n});
            if (std::memcmp(w.k, k.data(), k.size()) || std::memcmp(w.v, v.data(), v.size())) return false;
        }
        return true;
    };
    CHECK(slot_ok(0, pos[0]));
    CHECK(slot_ok(1, pos[1]));
    CHECK(kv.seq_len(2) == 0);
    // Fill slot 1 to capacity with garbage, then overflow: slot 0 untouched, cursor unchanged.
    for (int l = 0; l < L; ++l) {
        KVSpan sp = kv.reserve(l, 1, C - pos[1]);
        std::memset(sp.k, 0xAB, size_t(sp.n) * rb);
        std::memset(sp.v, 0xCD, size_t(sp.n) * rb);
    }
    CHECK(kv.length(0, 1) == C);
    CHECK(throws<std::length_error>([&] { kv.reserve(0, 1, 1); }));
    CHECK(kv.length(0, 1) == C);
    CHECK(slot_ok(0, pos[0]));
    // Slot 2's region is still the zero page; slot 1 writes did not bleed into it.
    bool zero = true;
    for (int l = 0; l < L; ++l)
        for (size_t i = 0; i < size_t(C) * rb; ++i)
            zero &= kv.k_base(l)[kv.offset(2, 0) + i] == 0 && kv.v_base(l)[kv.offset(2, 0) + i] == 0;
    CHECK(zero);
    // Truncate / reset slot 1: slot 0 unaffected; slot 1 re-appends cleanly.
    kv.truncate(1, 10);
    CHECK(kv.seq_len(1) == 10 && kv.length(1, 1) == 10);
    CHECK(slot_ok(0, pos[0]));
    kv.reset(1);
    CHECK(kv.seq_len(1) == 0);
    for (int l = 0; l < L; ++l) {
        auto k = rows(0, l, 1, 0, 5, rb), v = rows(1, l, 1, 0, 5, rb);
        kv.append(l, 1, k.data(), v.data(), 5);
    }
    CHECK(slot_ok(1, 5));
    CHECK(slot_ok(0, pos[0]));
}

static void test_kv_cursor_semantics() {
    KVCache kv({3, 1, 64, 1, 256});
    const size_t rb = kv.row_bytes();
    auto k = rows(0, 0, 0, 0, 10, rb);
    kv.append(0, 0, k.data(), k.data(), 10);
    kv.append(1, 0, k.data(), k.data(), 6);
    CHECK(kv.seq_len(0) == 0);  // layer 2 holds nothing yet
    kv.append(2, 0, k.data(), k.data(), 8);
    CHECK(kv.seq_len(0) == 6);  // min over layers
    kv.truncate(0, 7);          // clamps: 10->7, 6 stays, 8->7
    CHECK(kv.length(0, 0) == 7 && kv.length(1, 0) == 6 && kv.length(2, 0) == 7);
    kv.truncate(0, 100);        // never grows
    CHECK(kv.length(0, 0) == 7);
    // bounds
    CHECK(throws<std::out_of_range>([&] { kv.view(1, 0, {0, 7}); }));
    CHECK(throws<std::out_of_range>([&] { kv.view(0, 0, {5, 4}); }));
    CHECK(throws<std::out_of_range>([&] { kv.view(0, 0, {-1, 2}); }));
    CHECK(throws<std::out_of_range>([&] { kv.view(3, 0, {0, 0}); }));
    CHECK(throws<std::out_of_range>([&] { kv.length(0, 1); }));
    CHECK(throws<std::invalid_argument>([&] { kv.append(0, 0, nullptr, nullptr, 1); }));
    CHECK(throws<std::invalid_argument>([&] { kv.truncate(0, -1); }));
    CHECK(throws<std::invalid_argument>([&] { KVCache bad({0, 1, 64, 1, 256}); }));
    CHECK(throws<std::invalid_argument>([&] { KVCache bad({1, 1, 0, 1, 256}); }));
    CHECK(throws<std::invalid_argument>([&] { chunk_ranges(0, 5, 0); }));
    KVView e = kv.view(0, 0, {7, 7});
    CHECK(e.n == 0);
    // Metal zero-copy contract: page-aligned bases, page-multiple mapped length.
    const size_t pg = size_t(getpagesize());
    for (int l = 0; l < 3; ++l) CHECK(aligned(kv.k_base(l), pg) && aligned(kv.v_base(l), pg));
    CHECK(kv.layer_mapped_bytes() % 16384 == 0);
}

static void test_indexer_cache() {
    for (int heads : {1, 4}) {
        const int L = 2, S = 2;
        const int64_t T = 1024;
        IndexerCache one({L, S, T, heads, 128}), ch({L, S, T, heads, 128});
        const size_t rb = one.key_row_bytes();
        CHECK(rb == size_t(heads) * 128 && one.k_heads() == heads);
        for (int s = 0; s < S; ++s)
            for (int l = 0; l < L; ++l) {
                auto key = rows(2, l, s, 0, T, rb);
                auto sc = scales(l, s, 0, T, heads);
                one.append(l, s, key.data(), sc.data(), T);
            }
        // chunked + interleaved slots, half via reserve()
        auto plan = chunk_ranges(0, T, 100);
        for (size_t ci = 0; ci < plan.size(); ++ci)
            for (int s = S - 1; s >= 0; --s)
                for (int l = 0; l < L; ++l) {
                    const TokenRange& r = plan[ci];
                    auto key = rows(2, l, s, r.begin, r.n(), rb);
                    auto sc = scales(l, s, 0, T, heads);
                    const float* scp = sc.data() + size_t(r.begin) * size_t(heads);
                    if (ci % 2) {
                        IndexerSpan sp = ch.reserve(l, s, r.n());
                        std::memcpy(sp.key, key.data(), key.size());
                        std::memcpy(sp.scale, scp, size_t(r.n()) * size_t(heads) * sizeof(float));
                    } else {
                        ch.append(l, s, key.data(), scp, r.n());
                    }
                }
        for (int s = 0; s < S; ++s)
            for (int l = 0; l < L; ++l) {
                auto key = rows(2, l, s, 0, T, rb);
                auto sc = scales(l, s, 0, T, heads);
                IndexerView a = one.view(l, s, {0, T}), b = ch.view(l, s, {0, T});
                CHECK(a.n == T && a.k_heads == heads && a.key_row_bytes == rb);
                CHECK(std::memcmp(a.key, key.data(), key.size()) == 0);
                CHECK(std::memcmp(a.scale, sc.data(), sc.size() * sizeof(float)) == 0);
                CHECK(std::memcmp(b.key, key.data(), key.size()) == 0);
                CHECK(std::memcmp(b.scale, sc.data(), sc.size() * sizeof(float)) == 0);
                IndexerView w = one.view(l, s, {37, 90});
                CHECK(w.key == one.key_base(l) + one.key_offset(s, 37));
                CHECK(reinterpret_cast<const uint8_t*>(w.scale) ==
                      reinterpret_cast<const uint8_t*>(one.scale_base(l)) + one.scale_offset(s, 37));
                CHECK(w.scale[0] == sc[37 * size_t(heads)]);
                CHECK(aligned(one.key_base(l), size_t(getpagesize())) && aligned(one.scale_base(l), size_t(getpagesize())));
            }
        // slot isolation under truncate
        one.truncate(1, 3);
        CHECK(one.seq_len(1) == 3 && one.seq_len(0) == T);
        auto key0 = rows(2, 1, 0, 0, T, rb);
        CHECK(std::memcmp(one.view(1, 0, {0, T}).key, key0.data(), key0.size()) == 0);
        CHECK(throws<std::length_error>([&] { one.reserve(0, 0, 1); }));
    }
}

static void test_gdp_state() {
    // Default shape = kernels/gdp: sizes are the contract the kernels bind to.
    GdpShape d;
    CHECK(d.s_floats() * 4 == 786432);
    CHECK(d.cq() == 3072 && d.ck() == 9216 && d.cv() == 4608 && d.conv_rows() == 3);
    CHECK(d.off_conv_q() == 786432 && d.off_conv_k() == 823296 && d.off_conv_v() == 933888);
    CHECK(d.layer_bytes() == 989184);
    CHECK(GdpStateStore::layer_stride(d) == 989184);
    CHECK(GdpStateStore::slot_stride(d, 32) == 31653888);
    CacheDims dims;
    CHECK(dims.gdp_bytes_per_seq() == 31653888);

    // Full-size store, 1 slot x 32 layers (30 MiB virtual, lazily committed).
    {
        GdpStateStore g({32, 1, d});
        CHECK(aligned(g.base(), size_t(getpagesize())));
        CHECK(g.block(0, 31) + d.layer_bytes() <= g.base() + g.reserved_bytes());
        CHECK(reinterpret_cast<uint8_t*>(g.conv_v(0, 5)) == g.base() + 5 * size_t(989184) + 933888);
        CHECK(g.S(0, 31)[0] == 0.f && g.conv_v(0, 31)[3 * 4608 - 1] == 0.f);  // zero = sequence start
    }

    // Small shape for slot semantics.
    GdpShape sm{2, 4, 3, 2, 4};
    GdpStateStore g({3, 4, sm});
    CHECK(g.layer_stride() % 256 == 0 && g.slot_stride() % 16384 == 0);
    auto fill = [&](int slot, float base) {
        for (int l = 0; l < 3; ++l) {
            float* S = g.S(slot, l);
            for (size_t i = 0; i < sm.s_floats(); ++i) S[i] = base + float(l * 1000 + int(i));
            for (size_t i = 0; i < sm.conv_rows() * sm.cq(); ++i) g.conv_q(slot, l)[i] = base - float(i);
            for (size_t i = 0; i < sm.conv_rows() * sm.ck(); ++i) g.conv_k(slot, l)[i] = base * 2 + float(i);
            for (size_t i = 0; i < sm.conv_rows() * sm.cv(); ++i) g.conv_v(slot, l)[i] = base * 3 + float(i);
        }
    };
    auto same = [&](int a, int b) {
        for (int l = 0; l < 3; ++l)
            if (std::memcmp(g.block(a, l), g.block(b, l), sm.layer_bytes())) return false;
        return true;
    };
    auto is_zero = [&](int s) {
        for (int l = 0; l < 3; ++l)
            for (size_t i = 0; i < sm.layer_bytes(); ++i)
                if (g.block(s, l)[i]) return false;
        return true;
    };
    fill(0, 1.f);
    fill(1, 5.f);
    CHECK(is_zero(2) && is_zero(3));  // isolation: writes to 0/1 never reach 2/3
    CHECK(!same(0, 1));
    g.copy(0, 3);  // snapshot
    CHECK(same(0, 3));
    fill(0, 9.f);  // advance
    CHECK(!same(0, 3));
    g.copy(3, 0);  // restore
    CHECK(same(0, 3) && g.S(0, 2)[5] == 1.f + 2005.f);
    CHECK(g.S(1, 0)[0] == 5.f);
    g.reset(0);
    CHECK(is_zero(0) && !is_zero(1));
    CHECK(throws<std::out_of_range>([&] { g.block(4, 0); }));
    CHECK(throws<std::out_of_range>([&] { g.block(0, 3); }));
    CHECK(throws<std::invalid_argument>([&] { GdpStateStore bad({0, 1, sm}); }));
}

// =============================== capacity ladder =========================================

static void test_capacity_ladder() {
    CacheDims dims;  // design-notes: 8 DSA, 1x256 fp8 K+V, indexer 1x128 fp8 + fp32 scale, 32 GDP
    CHECK(dims.kv_bytes_per_token() == 8 * 2 * 256);
    CHECK(dims.indexer_bytes_per_token() == 8 * 132);
    const double GB = 1e9;
    // Design-notes budget lines: OS 5 GB, dense 13.66 GB, headroom 5 GB, total 64 GB.
    const double fixed_gb = 5.0 + 13.66 + 5.0, total_gb = 64.0;
    std::printf("    %-5s %9s %10s %7s %10s %9s %10s %12s %12s\n", "ctx", "KV GB", "notes GB", "delta",
                "indexer GB", "GDP MB", "total GB", "arena(notes)", "arena(exact)");
    for (const LadderRung& r : kContextLadder) {
        CacheBudget b = cache_budget(dims, r.ctx_tokens, 1);
        // 1. exact arithmetic
        CHECK(b.kv == uint64_t(r.ctx_tokens) * dims.dsa_layers * 2 * 256);
        CHECK(b.indexer == uint64_t(r.ctx_tokens) * dims.dsa_layers * (128 + 4));
        CHECK(b.gdp == 31653888ull);
        CHECK(b.total() == b.kv + b.indexer + b.gdp);
        // 2. the ladder's KV column is the exact KV rounded to its printed precision.
        CHECK(std::fabs(double(b.kv) / GB - r.kv_gb) <= 0.05);
        // 3. "Arena left" column = 64 - (OS + dense + headroom) - KV - indexer, to within rounding.
        const double arena_exact = total_gb - fixed_gb - double(b.total()) / GB;
        CHECK(std::fabs(arena_exact - r.arena_left_gb) <= 0.7);
        std::printf("    %-5s %9.3f %10.2f %6.1f%% %10.3f %9.1f %10.3f %12.1f %12.1f\n", r.label,
                    double(b.kv) / GB, r.kv_gb, double(b.kv) / GB / r.kv_gb * 100 - 100,
                    double(b.indexer) / GB, double(b.gdp) / 1e6,
                    double(b.total()) / GB, r.arena_left_gb, arena_exact);
    }
    // batch scales linearly in every bucket
    CacheBudget b1 = cache_budget(dims, 131072, 1), b3 = cache_budget(dims, 131072, 3);
    CHECK(b3.kv == 3 * b1.kv && b3.indexer == 3 * b1.indexer && b3.gdp == 3 * b1.gdp);
    // The accounting function agrees with what the stores actually reserve.
    CacheDims small = dims;
    small.dsa_layers = 3;
    small.gdp_layers = 2;
    small.gdp = GdpShape{2, 4, 3, 2, 4};
    {
        const int64_t ctx = 1000;
        const int batch = 2;
        CacheBudget b = cache_budget(small, ctx, batch);
        KVCache kv({3, batch, ctx, 1, 256});
        IndexerCache ix({3, batch, ctx, 1, 128});
        GdpStateStore g({2, batch, small.gdp});
        const uint64_t pg = 16384, slack = 2 * 3 * pg;  // < 1 page per (plane, layer)
        CHECK(kv.reserved_bytes() >= b.kv && kv.reserved_bytes() - b.kv < slack);
        CHECK(ix.reserved_bytes() >= b.indexer && ix.reserved_bytes() - b.indexer < slack);
        CHECK(g.reserved_bytes() == b.gdp);
    }
    // 8-DSA-layer reading (REPORT-gdp.md section 7 manifest census): same function, other dims.
    CacheDims census = dims;
    census.dsa_layers = 8;
    CacheBudget c1m = cache_budget(census, int64_t(1) << 20, 1);
    CHECK(c1m.kv == (uint64_t(1) << 20) * 8 * 512);
    std::printf("    (8-DSA census reading @1M: KV %.3f GB, indexer %.3f GB)\n", double(c1m.kv) / GB,
                double(c1m.indexer) / GB);
}

// =============================== sampler ================================================

// Independent reference of the documented pipeline (double, full sort).
static std::vector<double> ref_probs(const std::vector<float>& l, SamplerParams p) {
    const size_t V = l.size();
    std::vector<double> pr(V, 0.0);
    size_t am = 0;
    for (size_t i = 1; i < V; ++i)
        if (l[i] > l[am]) am = i;
    if (p.temperature == 0.f) {
        pr[am] = 1.0;
        return pr;
    }
    double Z = 0.0;
    for (size_t i = 0; i < V; ++i) Z += std::exp((double(l[i]) - double(l[am])) / double(p.temperature));
    double pmax = 0.0;
    for (size_t i = 0; i < V; ++i) {
        pr[i] = std::exp((double(l[i]) - double(l[am])) / double(p.temperature)) / Z;
        pmax = std::max(pmax, pr[i]);
    }
    for (size_t i = 0; i < V; ++i)
        if (pr[i] < double(p.min_p) * pmax) pr[i] = 0.0;
    double s = 0.0;
    for (double x : pr) s += x;
    for (double& x : pr) x /= s;
    if (p.top_p < 1.f) {
        std::vector<size_t> idx(V);
        for (size_t i = 0; i < V; ++i) idx[i] = i;
        std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return pr[a] > pr[b]; });
        double cum = 0.0;
        bool done = false;
        for (size_t i : idx) {
            if (done) pr[i] = 0.0;
            else if (pr[i] > 0.0) {
                cum += pr[i];
                if (cum >= double(p.top_p) - 1e-12) done = true;
            }
        }
        s = 0.0;
        for (double x : pr) s += x;
        for (double& x : pr) x /= s;
    }
    return pr;
}

static bool probs_match(const std::vector<float>& got, const std::vector<double>& want, double tol = 1e-6) {
    if (got.size() != want.size()) return false;
    for (size_t i = 0; i < got.size(); ++i) {
        if ((got[i] == 0.f) != (float(want[i]) == 0.f)) return false;  // support (after float rounding) exact
        if (std::fabs(double(got[i]) - want[i]) > tol) return false;
    }
    return true;
}

// Empirical frequencies of N draws vs the reference distribution: zero-probability
// tokens must never appear; others within 5 sigma.
static bool freq_ok(const char* what, const std::vector<float>& logits, SamplerParams p, uint64_t seed, int N) {
    Sampler s(p, seed);
    const int V = int(logits.size());
    std::vector<int> cnt(size_t(V), 0);
    for (int i = 0; i < N; ++i) ++cnt[size_t(s.sample(logits.data(), V))];
    auto ref = ref_probs(logits, p);
    bool ok = true;
    double worst = 0.0;
    for (int i = 0; i < V; ++i) {
        double f = double(cnt[size_t(i)]) / N, q = ref[size_t(i)];
        if (q == 0.0) {
            ok &= cnt[size_t(i)] == 0;
            continue;
        }
        double sig = std::sqrt(q * (1 - q) / N), z = std::fabs(f - q) / std::max(sig, 1e-12);
        worst = std::max(worst, z);
        ok &= z < 5.0;
    }
    std::printf("    %-34s N=%d  max |z| = %.2f\n", what, N, worst);
    return ok;
}

static void test_rng_known_answer() {
    const uint64_t want[3][5] = {
        {0x99ec5f36cb75f2b4ull, 0xbf6e1f784956452aull, 0x1a5f849d4933e6e0ull, 0x6aa594f1262d2d2cull, 0xbba5ad4a1f842e59ull},
        {0x15780b2e0c2ec716ull, 0x6104d9866d113a7eull, 0xae17533239e499a1ull, 0xecb8ad4703b360a1ull, 0xfde6dc7fe2ec5e64ull},
        {0xc5555444a74d7e83ull, 0x65c30d37b4b16e38ull, 0x54f773200a4efa23ull, 0x429aed75fb958af7ull, 0xfb0e1dd69c255b2eull}};
    const uint64_t seeds[3] = {0, 42, 0xDEADBEEF};
    for (int s = 0; s < 3; ++s) {
        Rng r(seeds[s]);
        for (int i = 0; i < 5; ++i) CHECK(r.next() == want[s][i]);
    }
    Rng r(7);
    double lo = 1, hi = 0;
    for (int i = 0; i < 100000; ++i) {
        double u = r.uniform();
        lo = std::min(lo, u);
        hi = std::max(hi, u);
    }
    CHECK(lo >= 0.0 && hi < 1.0 && lo < 1e-3 && hi > 1 - 1e-3);
}

static void test_sampler_determinism() {
    // Full vocab (262,144) with model-card defaults.
    const int V = 262144;
    std::vector<float> lg(static_cast<size_t>(V));
    Rng g(123);
    for (auto& x : lg) x = float(g.uniform() * 12.0 - 6.0);
    Sampler a(SamplerParams{}, 99), b(SamplerParams{}, 99), c(SamplerParams{}, 100);
    std::vector<int32_t> sa, sb, sc;
    for (int i = 0; i < 24; ++i) {
        lg[size_t(i * 7919) % size_t(V)] += 1.0f;  // vary the distribution over steps
        sa.push_back(a.sample(lg.data(), V));
        sb.push_back(b.sample(lg.data(), V));
        sc.push_back(c.sample(lg.data(), V));
    }
    CHECK(sa == sb);
    CHECK(sa != sc);
    CHECK(probs_match(a.last_probs(), ref_probs(lg, SamplerParams{}), 1e-9));
    // Small vocab, many draws, several param sets: same seed -> same stream; reseed reproduces.
    std::vector<float> sm(100);
    for (auto& x : sm) x = float(g.uniform() * 4.0);
    for (SamplerParams p : {SamplerParams{}, SamplerParams{0.7f, 0.9f, 0.05f}, SamplerParams{0.f, 1.f, 0.f}}) {
        Sampler x(p, 5), y(p, 5);
        std::vector<int32_t> ox, oy;
        for (int i = 0; i < 2000; ++i) {
            ox.push_back(x.sample(sm.data(), 100));
            oy.push_back(y.sample(sm.data(), 100));
        }
        CHECK(ox == oy);
        x.rng().reseed(5);
        bool same = true;
        for (int i = 0; i < 2000; ++i) same &= x.sample(sm.data(), 100) == ox[size_t(i)];
        CHECK(same);
    }
}

static void test_sampler_distributions() {
    const int N = 200000;
    SamplerParams def;  // 1.0 / 1.0 / 0.005
    CHECK(def.temperature == 1.0f && def.top_p == 1.0f && def.min_p == 0.005f);
    std::vector<float> probs;

    // uniform-random logits in [-6, 6): exp(-12) << 0.005, so min_p filters a tail
    {
        std::vector<float> l(16);
        Rng g(1);
        for (auto& x : l) x = float(g.uniform() * 12.0 - 6.0);
        auto ref = ref_probs(l, def);
        int zeros = int(std::count(ref.begin(), ref.end(), 0.0));
        CHECK(zeros > 0 && zeros < 16);
        CHECK(freq_ok("uniform-random logits (defaults)", l, def, 11, N));
    }
    // peaked: one logit at +10. Others sit at e^-10 relative < min_p -> never sampled.
    {
        std::vector<float> l(16, 0.f);
        l[9] = 10.f;
        Sampler s(def, 3);
        bool all9 = true;
        for (int i = 0; i < 20000; ++i) all9 &= s.sample(l.data(), 16) == 9;
        CHECK(all9);
        CHECK(probs_match(s.probs(l.data(), 16), ref_probs(l, def)));
        // with min_p disabled the tail is reachable, at the exact softmax rate
        SamplerParams nomin{1.f, 1.f, 0.f};
        auto ref = ref_probs(l, nomin);
        CHECK(ref[0] > 0.0 && ref[0] < 1e-4);
        CHECK(freq_ok("peaked, min_p=0", l, nomin, 4, N));
    }
    // tied: two maxima split evenly, a tail at e^-5 relative (> min_p) is kept
    {
        std::vector<float> l(8, 0.f);
        l[2] = l[5] = 5.f;
        auto ref = ref_probs(l, def);
        CHECK(ref[2] == ref[5] && ref[0] > 0.0);
        CHECK(freq_ok("tied maxima (defaults)", l, def, 5, N));
        // greedy ties -> lowest id
        Sampler gr(SamplerParams{0.f, 1.f, 0.005f}, 0);
        CHECK(gr.sample(l.data(), 8) == 2);
        // top_p 0.4 (< p of one tied max, 0.49): the tie is broken by id, so only token 2 survives
        Sampler tp(SamplerParams{1.f, 0.4f, 0.f}, 0);
        auto& pp = tp.probs(l.data(), 8);
        CHECK(pp[2] == 1.f && pp[5] == 0.f);
    }
    // all-equal: exactly uniform
    {
        std::vector<float> l(10, 1.25f);
        Sampler s(def, 0);
        auto& pp = s.probs(l.data(), 10);
        bool uni = true;
        for (float x : pp) uni &= std::fabs(double(x) - 0.1) < 1e-7;
        CHECK(uni);
        CHECK(freq_ok("all-equal", l, def, 6, N));
    }
    // single nonzero: every other logit -inf (and V == 1)
    {
        std::vector<float> l(12, -INFINITY);
        l[7] = -3.f;
        Sampler s(def, 8);
        bool all7 = true;
        for (int i = 0; i < 5000; ++i) all7 &= s.sample(l.data(), 12) == 7;
        CHECK(all7);
        CHECK(s.last_probs()[7] == 1.f);
        float one = 0.f;
        CHECK(s.sample(&one, 1) == 0);
    }
    // temperature / top_p / min_p vs the reference, random cases
    {
        Rng g(77);
        int ok = 0, total = 0;
        for (int c = 0; c < 200; ++c) {
            int V = 2 + int(g.next() % 60);
            std::vector<float> l(static_cast<size_t>(V));
            for (auto& x : l) x = float((g.uniform() - 0.5) * (1 + c % 9));
            SamplerParams p{float(g.uniform() * 2.0), c % 3 ? float(0.05 + 0.95 * g.uniform()) : 1.f,
                            c % 4 ? float(g.uniform() * 0.2) : 0.f};
            if (c % 10 == 0) p.temperature = 0.f;
            std::vector<float> got(static_cast<size_t>(V));
            sampler_probs(l.data(), V, p, got.data());
            ++total;
            ok += probs_match(got, ref_probs(l, p), 2e-6);
        }
        CHECK(ok == total);
        std::printf("    processed distribution == reference: %d/%d random (T, top_p, min_p) cases\n", ok, total);
    }
    // threshold sides: min_p keeps 0.0051 relative, drops 0.0049 relative
    {
        std::vector<float> l = {0.f, float(std::log(0.0051)), float(std::log(0.0049))};
        Sampler s(def, 0);
        auto& pp = s.probs(l.data(), 3);
        CHECK(pp[1] > 0.f && pp[2] == 0.f);
    }
    // temperature flattens toward the reference at T = 2
    {
        std::vector<float> l = {0.f, 1.f, 2.f, 3.f};
        CHECK(freq_ok("temperature 2.0", l, SamplerParams{2.f, 1.f, 0.005f}, 9, N));
        CHECK(freq_ok("top_p 0.8 + T 0.7", l, SamplerParams{0.7f, 0.8f, 0.005f}, 10, N));
    }
    // invalid input
    {
        std::vector<float> l = {0.f, NAN};
        float out[2];
        CHECK(throws<std::invalid_argument>([&] { sampler_probs(l.data(), 2, def, out); }));
        l = {-INFINITY, -INFINITY};
        CHECK(throws<std::invalid_argument>([&] { sampler_probs(l.data(), 2, def, out); }));
        l = {0.f, INFINITY};
        CHECK(throws<std::invalid_argument>([&] { sampler_probs(l.data(), 2, def, out); }));
        l = {0.f, 0.f};
        CHECK(throws<std::invalid_argument>([&] { sampler_probs(l.data(), 2, SamplerParams{1.f, 0.f, 0.f}, out); }));
        // the same checks inside the vectorized blocks (V = 100: 6 blocks of 16 + a 4-tail)
        std::vector<float> wide(100), wout(100);
        for (int pos : {37, 98}) {
            for (float bad : {NAN, INFINITY}) {
                std::fill(wide.begin(), wide.end(), 0.5f);
                wide[size_t(pos)] = bad;
                CHECK(throws<std::invalid_argument>([&] { sampler_probs(wide.data(), 100, def, wout.data()); }));
            }
        }
        std::fill(wide.begin(), wide.end(), -INFINITY);
        CHECK(throws<std::invalid_argument>([&] { sampler_probs(wide.data(), 100, def, wout.data()); }));
        wide[99] = -3.f;   // the only finite logit, in the tail
        CHECK(sampler_probs(wide.data(), 100, def, wout.data()) == 1 && wout[99] == 1.f);
        float z[2] = {0.f, 0.f};
        CHECK(throws<std::invalid_argument>([&] { sample_from_probs(z, 2, 0.5); }));
    }
}

// Verbatim copy of sampler_probs / sample_from_probs as of 8827cc3 (before the lm-head
// round's fast path): the fast path must reproduce every output bit of it.
static int old_sampler_probs(const float* logits, int V, const SamplerParams& p, float* probs) {
    int arg = -1;
    float mx = -INFINITY;
    for (int i = 0; i < V; ++i) {
        float l = logits[i];
        if (l > mx) { mx = l; arg = i; }
    }
    if (p.temperature == 0.f) {
        std::fill(probs, probs + V, 0.f);
        probs[arg] = 1.f;
        return 1;
    }
    std::vector<double> e(static_cast<size_t>(V));
    const double invT = 1.0 / double(p.temperature);
    const double thr = p.min_p > 0.f ? double(p.min_p) : 0.0;
    double kept = 0.0;
    int n_kept = 0;
    for (int i = 0; i < V; ++i) {
        double x = std::exp((double(logits[i]) - double(mx)) * invT);
        if (x <= 0.0 || x < thr) x = 0.0;
        e[size_t(i)] = x;
        if (x > 0.0) { kept += x; ++n_kept; }
    }
    if (p.top_p < 1.f && n_kept > 1) {
        std::vector<int> idx;
        idx.reserve(size_t(n_kept));
        for (int i = 0; i < V; ++i)
            if (e[size_t(i)] > 0.0) idx.push_back(i);
        std::sort(idx.begin(), idx.end(), [&](int a, int b) {
            return e[size_t(a)] != e[size_t(b)] ? e[size_t(a)] > e[size_t(b)] : a < b;
        });
        const double target = double(p.top_p) * kept;
        double cum = 0.0;
        size_t cut = idx.size();
        for (size_t j = 0; j < idx.size(); ++j) {
            cum += e[size_t(idx[j])];
            if (cum >= target) { cut = j + 1; break; }
        }
        kept = 0.0;
        for (size_t j = 0; j < cut; ++j) kept += e[size_t(idx[j])];
        for (size_t j = cut; j < idx.size(); ++j) e[size_t(idx[j])] = 0.0;
        n_kept = int(cut);
    }
    const double inv = 1.0 / kept;
    for (int i = 0; i < V; ++i) probs[i] = float(e[size_t(i)] * inv);
    return n_kept;
}
static int32_t old_sample_from_probs(const float* probs, int V, double u) {
    double total = 0.0;
    int last = -1;
    for (int i = 0; i < V; ++i)
        if (probs[i] > 0.f) { total += probs[i]; last = i; }
    const double target = u * total;
    double cum = 0.0;
    for (int i = 0; i < V; ++i) {
        cum += probs[i];
        if (cum > target && probs[i] > 0.f) return i;
    }
    return last;
}

// The lm-head round's sampler fast path (min_p pre-cut without exp, partial top_p sort,
// draw over candidate ids) == the plain implementation, bit for bit: probs, n_kept and the
// sampled token for the same uniform, over V = 262144 and small-V edge cases.
static void test_sampler_fastpath() {
    Rng g(2026);
    auto gauss = [&] {
        double u1 = g.uniform(), u2 = g.uniform();
        if (u1 < 1e-300) u1 = 1e-300;
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    };
    struct Case { std::vector<float> l; const char* what; };
    std::vector<Case> cases;
    {   // real-vocab-sized logits: gaussian body + a few spikes, ties and -inf bans
        std::vector<float> l(262144);
        for (auto& x : l) x = float(3.0 * gauss());
        for (int k = 0; k < 8; ++k) l[size_t(g.next() % l.size())] = float(14 + k * 0.5);
        l[100] = l[200] = l[300] = 16.f;   // a three-way tie at the top
        for (int k = 0; k < 1000; ++k) l[size_t(g.next() % l.size())] = -INFINITY;
        cases.push_back({l, "V=262144 gaussian+spikes+ties+bans"});
        std::vector<float> flat(262144, 0.25f);
        cases.push_back({flat, "V=262144 all equal"});
        // experts-gap round (NEON argmax + float min_p pre-cut): V not a multiple of 16 with
        // the max in the scalar tail; a -0 / +0 tie at the top; logits packed around the
        // default min_p cut at a large |max| (pre-cut margin vs the exact double test).
        std::vector<float> tail(262147);
        for (auto& x : tail) x = float(3.0 * gauss());
        tail[262146] = 30.f;
        tail[5] = 30.f - 0.5f;
        cases.push_back({tail, "V=262147 max in the tail"});
        std::vector<float> zeros(4099);
        for (auto& x : zeros) x = float(-1.0 - std::fabs(gauss()));
        zeros[17] = -0.f;
        zeros[40] = 0.f;
        zeros[4098] = -0.f;
        cases.push_back({zeros, "V=4099 -0/+0 tie at the top"});
        std::vector<float> cut(70001);
        const double mxc = 1000.0;
        for (size_t k = 0; k < cut.size(); ++k)
            cut[k] = float(mxc + std::log(0.005) + (double(int(k % 401)) - 200.0) * 1e-6 + (k % 7 == 0 ? -3.0 * std::fabs(gauss()) : 0.0));
        cut[12345] = float(mxc);
        cases.push_back({cut, "V=70001 logits packed at the min_p cut, max 1000"});
    }
    for (int c = 0; c < 60; ++c) {   // small V, including exact min_p boundaries
        const int V = 2 + int(g.next() % 300);
        std::vector<float> l(static_cast<size_t>(V));
        for (auto& x : l) x = float((g.uniform() - 0.5) * (1 + c % 13));
        if (c % 5 == 0) l[0] = float(l[1] + std::log(0.005));   // a logit right at the default min_p cut
        if (c % 7 == 0) l[size_t(V - 1)] = -INFINITY;
        cases.push_back({l, "small V"});
    }
    const float temps[] = {0.f, 0.01f, 0.3f, 0.7f, 1.f, 1.7f};
    const float top_ps[] = {1.f, 0.95f, 0.5f, 0.02f};
    const float min_ps[] = {0.005f, 0.f, 0.05f, 1.f, -0.1f};
    int n = 0, bad = 0;
    for (const Case& cs : cases) {
        const int V = int(cs.l.size());
        std::vector<float> a(static_cast<size_t>(V)), b(static_cast<size_t>(V));
        for (float T : temps)
            for (float tp : top_ps)
                for (float mp : min_ps) {
                    if (V > 1000 && !(mp == 0.005f || mp == 0.f) && T != 1.f) continue;   // keep the big-V grid small
                    const SamplerParams p{T, tp, mp};
                    const int ka = sampler_probs(cs.l.data(), V, p, a.data());
                    const int kb = old_sampler_probs(cs.l.data(), V, p, b.data());
                    Sampler s(p, 1000 + uint64_t(n));
                    Rng r(1000 + uint64_t(n));
                    bool draws = true;
                    for (int d = 0; d < 8; ++d) draws &= s.sample(cs.l.data(), V) == old_sample_from_probs(b.data(), V, r.uniform());
                    const bool ok = ka == kb && std::memcmp(a.data(), b.data(), a.size() * 4) == 0 && draws &&
                                    sample_from_probs(a.data(), V, 0.37) == old_sample_from_probs(b.data(), V, 0.37);
                    ++n;
                    if (!ok && ++bad <= 5)
                        std::printf("    MISMATCH %s T %.2f top_p %.2f min_p %.3f: n_kept %d vs %d\n", cs.what, T, tp, mp, ka, kb);
                }
    }
    CHECK(bad == 0);
    // cost at V = 262144, model-card defaults and a top_p setting
    const std::vector<float>& big = cases[0].l;
    std::vector<float> pr(big.size());
    auto time = [&](auto&& fn) {
        double best = 1e30;
        for (int i = 0; i < 5; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            fn();
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        return best;
    };
    const SamplerParams def{}, tp{0.7f, 0.95f, 0.f};
    Sampler sd(def, 1), st(tp, 1);
    const double t_old_d = time([&] { old_sample_from_probs(pr.data(), int(pr.size()), (old_sampler_probs(big.data(), int(big.size()), def, pr.data()), 0.5)); });
    const double t_new_d = time([&] { sd.sample(big.data(), int(big.size())); });
    const double t_old_t = time([&] { old_sample_from_probs(pr.data(), int(pr.size()), (old_sampler_probs(big.data(), int(big.size()), tp, pr.data()), 0.5)); });
    const double t_new_t = time([&] { st.sample(big.data(), int(big.size())); });
    std::printf("    fast path == plain implementation (probs bits, n_kept, 8 draws each): %d/%d parameter x logit cases\n", n - bad, n);
    std::printf("    V=262144 sample(): defaults (T 1, min_p 0.005) %.2f -> %.2f ms; T 0.7 top_p 0.95 %.2f -> %.2f ms\n", t_old_d,
                t_new_d, t_old_t, t_new_t);
}

// =============================== MTP ====================================================

// Brute-force reference of the speculative step: explicit residual vector in double
// sums, inverse CDF by linear scan, same randomness contract (mtp.hpp).
struct BfStep {
    int k = 0;
    std::vector<int32_t> toks;
};
static int32_t bf_draw(const std::vector<float>& w, double u) {
    double Z = 0.0;
    for (float x : w) Z += x > 0.f ? double(x) : 0.0;
    double c = 0.0;
    int32_t last = -1;
    for (size_t i = 0; i < w.size(); ++i) {
        if (w[i] <= 0.f) continue;
        last = int32_t(i);
        c += double(w[i]);
        if (c > u * Z) return int32_t(i);
    }
    return last;
}
static BfStep bf_verify(const std::vector<std::vector<float>>& p, const std::vector<std::vector<float>>& q,
                        const std::vector<int32_t>& d, Rng& rng) {
    BfStep r;
    for (size_t i = 0; i < d.size(); ++i) {
        double pt = p[i][size_t(d[i])], qt = q[i][size_t(d[i])];
        double accept_prob;
        if (qt == 0.0) accept_prob = pt > 0.0 ? 1.0 : 0.0;
        else accept_prob = pt / qt < 1.0 ? pt / qt : 1.0;
        if (rng.uniform() < accept_prob) {
            r.toks.push_back(d[i]);
            ++r.k;
            continue;
        }
        std::vector<float> res(p[i].size());
        bool any = false;
        for (size_t x = 0; x < res.size(); ++x) {
            float v = p[i][x] - q[i][x];  // residual defined on float p - q (mtp.hpp)
            res[x] = v > 0.f ? v : 0.f;
            any |= res[x] > 0.f;
        }
        r.toks.push_back(bf_draw(any ? res : p[i], rng.uniform()));
        return r;
    }
    r.toks.push_back(bf_draw(p[d.size()], rng.uniform()));
    return r;
}

static std::vector<float> probs_of(const std::vector<float>& l, SamplerParams sp) {
    std::vector<float> out(l.size());
    sampler_probs(l.data(), int(l.size()), sp, out.data());
    return out;
}

static void test_mtp_verify_vs_bruteforce() {
    Rng g(2024);
    int n_all_accept = 0, n_zero_accept = 0, n_partial = 0, n_nodraft = 0, n_match = 0;
    const int CASES = 200;
    std::vector<float> scratch;
    for (int c = 0; c < CASES; ++c) {
        const int kind = c % 5;
        const int V = 2 + int(g.next() % 47);
        int n = kind == 4 ? int(g.next() % 4) : 3;
        SamplerParams sp{kind == 3 ? 0.f : 1.f, 1.f, 0.005f};
        auto rand_logits = [&](double scale) {
            std::vector<float> l(static_cast<size_t>(V));
            for (auto& x : l) x = float((g.uniform() - 0.5) * scale);
            return l;
        };
        std::vector<std::vector<float>> P(size_t(n) + 1), Q(static_cast<size_t>(n));
        std::vector<int32_t> D(static_cast<size_t>(n));
        for (int i = 0; i <= n; ++i) P[size_t(i)] = probs_of(rand_logits(6.0), sp);
        for (int i = 0; i < n; ++i) {
            if (kind == 1) Q[size_t(i)] = P[size_t(i)];  // draft == target: all accept
            else if (kind == 4) {                       // draft = target logits + noise
                std::vector<float> l = rand_logits(1.0);
                for (int x = 0; x < V; ++x) l[size_t(x)] += float(std::log(std::max(1e-30, double(P[size_t(i)][size_t(x)]))));
                Q[size_t(i)] = probs_of(l, sp);
            } else Q[size_t(i)] = probs_of(rand_logits(6.0), sp);
            D[size_t(i)] = sample_from_probs(Q[size_t(i)].data(), V, g.uniform());  // drafter samples from q
            if (kind == 2) {  // target assigns the draft zero mass: all reject
                auto& pi = P[size_t(i)];
                if (pi[size_t(D[size_t(i)])] == 1.f) pi[size_t((D[size_t(i)] + 1) % V)] = 1.f;
                pi[size_t(D[size_t(i)])] = 0.f;
                float s = 0.f;
                for (float x : pi) s += x;
                for (float& x : pi) x /= s;
            }
        }
        DraftProposal dp;
        dp.n = n;
        for (int i = 0; i < n; ++i) {
            dp.tokens[i] = D[size_t(i)];
            dp.q[i] = Q[size_t(i)].data();
        }
        const float* pp[kMtpDepth + 1];
        for (int i = 0; i <= n; ++i) pp[i] = P[size_t(i)].data();

        const uint64_t seed = mix(uint64_t(c));
        Rng r1(seed), r2(seed);
        VerifyResult got = speculative_verify(dp, pp, V, r1, scratch);
        BfStep want = bf_verify(P, Q, D, r2);
        {   // candidate id lists (sampler_probs_ids): the same decision and the same draws as the dense
            // scans; stale residual entries outside the lists must not matter. Odd cases: mixed null rows.
            std::vector<std::vector<int>> ids(size_t(n) + 1);
            const std::vector<int>* ip[kMtpDepth + 1] = {};
            for (int i = 0; i <= n; ++i) {
                for (int x = 0; x < V; ++x)
                    if (P[size_t(i)][size_t(x)] > 0.f || x % 7 == c % 7) ids[size_t(i)].push_back(x);   // a superset
                if (c % 2 == 0 || i % 2 == 0) ip[i] = &ids[size_t(i)];
            }
            std::vector<float> stale(size_t(V), 9.f);
            Rng r3(seed);
            const VerifyResult g3 = speculative_verify(dp, pp, V, r3, stale, ip);
            CHECK(g3.n_tokens == got.n_tokens && g3.n_accepted == got.n_accepted && g3.all_accepted == got.all_accepted &&
                  std::equal(got.tokens, got.tokens + got.n_tokens, g3.tokens) &&
                  std::memcmp(r1.state(), r3.state(), 4 * sizeof(uint64_t)) == 0);
        }
        bool match = got.n_accepted == want.k && got.n_tokens == int(want.toks.size()) &&
                     got.all_accepted == (want.k == n) && got.n_drafted == n &&
                     std::equal(want.toks.begin(), want.toks.end(), got.tokens) &&
                     std::memcmp(r1.state(), r2.state(), 4 * sizeof(uint64_t)) == 0;  // same draws consumed
        CHECK(match);
        n_match += match;
        // every emitted token has nonzero target probability at its position
        for (int i = 0; i < got.n_tokens; ++i) CHECK(P[size_t(i)][size_t(got.tokens[i])] > 0.f);
        if (kind == 1) CHECK(got.all_accepted && got.n_tokens == 4);
        if (kind == 2) CHECK(got.n_accepted == 0 && got.n_tokens == 1);
        if (n == 0) ++n_nodraft;
        else if (got.n_accepted == n) ++n_all_accept;
        else if (got.n_accepted == 0) ++n_zero_accept;
        else ++n_partial;
    }
    std::printf("    %d/%d match  (all-accept %d, all-reject %d, partial %d, no-draft %d)\n", n_match, CASES,
                n_all_accept, n_zero_accept, n_partial, n_nodraft);
    CHECK(n_all_accept >= 40 && n_zero_accept >= 40 && n_partial >= 10 && n_nodraft >= 5);
}

// ---- synthetic "model" for decode-loop tests --------------------------------------------
// Target logits are a pure function of the prefix. The drafter sees the same function
// plus prefix-keyed noise (`noise`). mode 1 = draft identical (all accept), mode 2 =
// drafter is one-hot on a token the target bans (all reject).
struct SynthModel {
    int V;
    double noise;
    int mode;
    static uint64_t hash(const std::vector<int32_t>& s, size_t n) {
        uint64_t h = 0x1234;
        for (size_t i = 0; i < n; ++i) h = mix(h ^ uint64_t(uint32_t(s[i])));
        return h;
    }
    int banned(uint64_t h) const { return int(h % uint64_t(V)); }
    std::vector<float> target_logits(uint64_t h) const {
        std::vector<float> l(static_cast<size_t>(V));
        for (int x = 0; x < V; ++x) l[size_t(x)] = float(double(mix(h + uint64_t(x)) % 10000) * 6e-4);
        if (mode == 2) l[size_t(banned(h))] = -INFINITY;
        return l;
    }
    std::vector<float> draft_logits(uint64_t h) const {
        if (mode == 2) {
            std::vector<float> l(size_t(V), -INFINITY);
            l[size_t(banned(h))] = 0.f;
            return l;
        }
        std::vector<float> l = target_logits(h);
        if (mode == 1) return l;
        for (int x = 0; x < V; ++x) l[size_t(x)] += float(noise * (double(mix(~h + uint64_t(x)) % 10000) * 2e-4 - 1.0));
        return l;
    }
};

class SynthDrafter : public DraftProvider {
public:
    SynthDrafter(const SynthModel& m, SamplerParams sp, uint64_t seed) : m_(m), sp_(sp), rng_(seed) {}
    void propose(const std::vector<int32_t>& seq, int max_n, DraftProposal& out) override {
        std::vector<int32_t> s = seq;
        out.n = max_n;
        for (int i = 0; i < max_n; ++i) {
            q_[i] = probs_of(m_.draft_logits(SynthModel::hash(s, s.size())), sp_);
            out.tokens[i] = sample_from_probs(q_[i].data(), m_.V, rng_.uniform());
            out.q[i] = q_[i].data();
            s.push_back(out.tokens[i]);
        }
    }

private:
    const SynthModel& m_;
    SamplerParams sp_;
    Rng rng_;
    std::vector<float> q_[kMtpDepth];
};

class SynthTarget : public TargetVerifier {
public:
    SynthTarget(const SynthModel& m, SamplerParams sp) : m_(m), sp_(sp) {}
    void verify(const std::vector<int32_t>& seq, const DraftProposal& d, const float** p_out) override {
        std::vector<int32_t> s = seq;
        for (int i = 0; i <= d.n; ++i) {
            p_[i] = probs_of(m_.target_logits(SynthModel::hash(s, s.size())), sp_);
            p_out[i] = p_[i].data();
            if (i < d.n) s.push_back(d.tokens[i]);
        }
    }
    void commit_target(const std::vector<int32_t>&, const VerifyResult&) override {}

private:
    const SynthModel& m_;
    SamplerParams sp_;
    std::vector<float> p_[kMtpDepth + 1];
};

// Brute-force decode loop: independent of MtpDecoder/speculative_verify/MtpStats.
struct BfRun {
    std::vector<int32_t> seq;
    uint64_t steps = 0, drafted = 0, accepted = 0, emitted = 0, all_acc = 0, zero_acc = 0;
    uint64_t drafted_at[3] = {}, accepted_at[3] = {}, hist[4] = {};
};
static BfRun bf_decode(const SynthModel& m, SamplerParams sp, std::vector<int32_t> seq, size_t until,
                       uint64_t draft_seed, uint64_t verify_seed) {
    BfRun r;
    Rng dr(draft_seed), vr(verify_seed);
    while (seq.size() < until) {
        std::vector<std::vector<float>> P, Q;
        std::vector<int32_t> D, s = seq;
        for (int i = 0; i < 3; ++i) {
            Q.push_back(probs_of(m.draft_logits(SynthModel::hash(s, s.size())), sp));
            D.push_back(bf_draw(Q.back(), dr.uniform()));
            s.push_back(D.back());
        }
        s = seq;
        for (int i = 0; i <= 3; ++i) {
            P.push_back(probs_of(m.target_logits(SynthModel::hash(s, s.size())), sp));
            if (i < 3) s.push_back(D[size_t(i)]);
        }
        BfStep st = bf_verify(P, Q, D, vr);
        seq.insert(seq.end(), st.toks.begin(), st.toks.end());
        ++r.steps;
        r.drafted += 3;
        r.accepted += uint64_t(st.k);
        r.emitted += st.toks.size();
        r.all_acc += st.k == 3;
        r.zero_acc += st.k == 0;
        for (int i = 0; i < 3; ++i) {
            if (i <= st.k) ++r.drafted_at[i];  // examined: all previous accepted
            if (i < st.k) ++r.accepted_at[i];
        }
        ++r.hist[st.k];
    }
    r.seq = seq;
    return r;
}

static void test_mtp_decoder_vs_bruteforce() {
    const int SEQS = 200;
    int n_ok = 0;
    MtpStats agg;
    double rate_by_mode[5] = {}, cnt_by_mode[5] = {};
    for (int sidx = 0; sidx < SEQS; ++sidx) {
        const int kind = sidx % 5;  // 0..2 noise levels, 3 identical, 4 disjoint
        SynthModel m{2 + int(mix(uint64_t(sidx)) % 40), kind == 0 ? 0.3 : kind == 1 ? 1.5 : 5.0,
                     kind == 3 ? 1 : kind == 4 ? 2 : 0};
        SamplerParams sp{sidx % 7 == 6 ? 0.f : 1.f, sidx % 11 == 10 ? 0.9f : 1.f, 0.005f};
        std::vector<int32_t> prompt;
        for (int i = 0; i < 1 + sidx % 5; ++i) prompt.push_back(int32_t(mix(uint64_t(sidx * 31 + i)) % uint64_t(m.V)));
        const size_t until = prompt.size() + 48;
        const uint64_t ds = mix(uint64_t(sidx) + 1000), vs = mix(uint64_t(sidx) + 2000);

        SynthDrafter drafter(m, sp, ds);
        SynthTarget target(m, sp);
        MtpDecoder dec(drafter, target, m.V, vs);
        std::vector<int32_t> seq = prompt;
        while (seq.size() < until) {
            size_t before = seq.size();
            int n = dec.step(seq);
            CHECK(n >= 1 && n <= 4 && seq.size() == before + size_t(n));
        }
        BfRun ref = bf_decode(m, sp, prompt, until, ds, vs);
        const MtpStats& st = dec.stats();
        bool ok = seq == ref.seq && st.steps == ref.steps && st.drafted == ref.drafted &&
                  st.accepted == ref.accepted && st.emitted == ref.emitted &&
                  st.emitted == seq.size() - prompt.size() && st.all_accept_steps == ref.all_acc &&
                  st.zero_accept_steps == ref.zero_acc;
        for (int i = 0; i < 3; ++i) ok &= st.drafted_at[i] == ref.drafted_at[i] && st.accepted_at[i] == ref.accepted_at[i];
        for (int i = 0; i < 4; ++i) ok &= st.accept_len_hist[i] == ref.hist[i];
        CHECK(ok);
        n_ok += ok;
        if (m.mode == 1 && sp.top_p == 1.f) CHECK(st.accepted == st.drafted && st.tokens_per_step() == 4.0);
        if (m.mode == 2) CHECK(st.accepted == 0 && st.zero_accept_steps == st.steps && st.tokens_per_step() == 1.0);
        rate_by_mode[kind] += st.acceptance_rate();
        cnt_by_mode[kind] += 1;
        agg.steps += st.steps;
        agg.drafted += st.drafted;
        agg.accepted += st.accepted;
        agg.emitted += st.emitted;
    }
    std::printf("    %d/%d sequences identical to brute force (tokens + all stats counters)\n", n_ok, SEQS);
    const char* names[5] = {"noise 0.3", "noise 1.5", "noise 5.0", "identical", "disjoint"};
    for (int k = 0; k < 5; ++k)
        std::printf("    mean acceptance %-10s %.3f\n", names[k], rate_by_mode[k] / cnt_by_mode[k]);
    std::printf("    aggregate: %llu steps, %llu drafted, %llu accepted, %.3f tok/step\n",
                (unsigned long long)agg.steps, (unsigned long long)agg.drafted,
                (unsigned long long)agg.accepted, agg.steps ? double(agg.emitted) / double(agg.steps) : 0.0);
    CHECK(n_ok == SEQS);
    // the noise ladder must order acceptance as expected
    CHECK(rate_by_mode[0] > rate_by_mode[1] && rate_by_mode[1] > rate_by_mode[2]);
}

static void test_mtp_stats_counters() {
    MtpStats s;
    auto R = [](int n, int k) {
        VerifyResult r;
        r.n_drafted = n;
        r.n_accepted = k;
        r.n_tokens = k + 1;
        r.all_accepted = k == n;
        return r;
    };
    for (auto r : {R(3, 3), R(3, 0), R(3, 1), R(0, 0), R(2, 2)}) s.add(r);
    CHECK(s.steps == 5 && s.drafted == 11 && s.accepted == 6 && s.emitted == 11);
    CHECK(s.all_accept_steps == 2 && s.zero_accept_steps == 1);
    CHECK(s.drafted_at[0] == 4 && s.drafted_at[1] == 3 && s.drafted_at[2] == 1);
    CHECK(s.accepted_at[0] == 3 && s.accepted_at[1] == 2 && s.accepted_at[2] == 1);
    CHECK(s.accept_len_hist[0] == 2 && s.accept_len_hist[1] == 1 && s.accept_len_hist[2] == 1 &&
          s.accept_len_hist[3] == 1);
    CHECK(std::fabs(s.acceptance_rate() - 6.0 / 11.0) < 1e-15 && std::fabs(s.tokens_per_step() - 2.2) < 1e-15);
    CHECK(std::fabs(s.acceptance_at(0) - 0.75) < 1e-15 && s.acceptance_at(2) == 1.0);
    MtpStats z;
    CHECK(z.acceptance_rate() == 0.0 && z.tokens_per_step() == 0.0);
}

// Distributional sanity of the correction: first emitted token ~ p_1, and the depth-1
// acceptance rate matches sum_x min(p_1(x), q_1(x)).
static void test_mtp_distribution() {
    const int V = 6, N = 200000;
    std::vector<std::vector<float>> P = {{.30f, .25f, .20f, .15f, .07f, .03f},
                                         {.1f, .2f, .3f, .2f, .1f, .1f},
                                         {.5f, .1f, .1f, .1f, .1f, .1f},
                                         {1 / 6.f, 1 / 6.f, 1 / 6.f, 1 / 6.f, 1 / 6.f, 1 / 6.f}};
    std::vector<std::vector<float>> Q = {{.05f, .10f, .40f, .05f, .30f, .10f},
                                         {.1f, .2f, .3f, .2f, .1f, .1f},
                                         {.2f, .2f, .2f, .2f, .1f, .1f}};
    double expect_acc = 0.0;
    for (int x = 0; x < V; ++x) expect_acc += std::min(P[0][size_t(x)], Q[0][size_t(x)]);
    Rng dr(5), vr(6);
    std::vector<float> scratch;
    std::vector<int> cnt(V, 0);
    int acc1 = 0;
    for (int t = 0; t < N; ++t) {
        DraftProposal d;
        d.n = 3;
        for (int i = 0; i < 3; ++i) {
            d.q[i] = Q[size_t(i)].data();
            d.tokens[i] = sample_from_probs(Q[size_t(i)].data(), V, dr.uniform());
        }
        const float* pp[4] = {P[0].data(), P[1].data(), P[2].data(), P[3].data()};
        VerifyResult r = speculative_verify(d, pp, V, vr, scratch);
        ++cnt[size_t(r.tokens[0])];
        acc1 += r.n_accepted >= 1;
    }
    double worst = 0.0;
    for (int x = 0; x < V; ++x) {
        double p = P[0][size_t(x)], f = double(cnt[size_t(x)]) / N, sig = std::sqrt(p * (1 - p) / N);
        worst = std::max(worst, std::fabs(f - p) / sig);
    }
    double a = double(acc1) / N, sa = std::sqrt(expect_acc * (1 - expect_acc) / N);
    std::printf("    first token vs p_1: max |z| = %.2f;  depth-1 acceptance %.4f vs sum min(p,q) = %.4f\n",
                worst, a, expect_acc);
    CHECK(worst < 5.0);
    CHECK(std::fabs(a - expect_acc) < 5 * sa);
}

// ---- unified SpecSession (metal-wiring, REPORT-orchestrator F7) ------------------------
// ONE class implements SpecSession AND both role halves. Before the unification the two
// halves' rollback hooks were both `commit`, so a class deriving from both had ONE
// override that MtpDecoder called twice per step. Checks: (1) driving the class through
// SpecSession& gives the same tokens + stats as driving its two halves separately;
// (2) each rollback hook runs exactly once per step, target before draft.
class UnifiedSynth final : public SpecSession, public DraftProvider, public TargetVerifier {
public:
    UnifiedSynth(const SynthModel& m, SamplerParams sp, uint64_t seed) : d_(m, sp, seed), t_(m, sp) {}
    void propose(const std::vector<int32_t>& seq, int max_n, DraftProposal& out) override { d_.propose(seq, max_n, out); }
    void verify(const std::vector<int32_t>& seq, const DraftProposal& d, const float** p_out) override { t_.verify(seq, d, p_out); }
    void commit(const std::vector<int32_t>& seq_after, const VerifyResult& r) override {
        commit_target(seq_after, r);
        commit_draft(seq_after, r);
    }
    void commit_target(const std::vector<int32_t>&, const VerifyResult&) override { order_ok &= (++tc == dc + 1); }
    void commit_draft(const std::vector<int32_t>&, const VerifyResult&) override { order_ok &= (++dc == tc); }
    uint64_t tc = 0, dc = 0;
    bool order_ok = true;

private:
    SynthDrafter d_;
    SynthTarget t_;
};

static void test_unified_session() {
    int same = 0;
    for (int sidx = 0; sidx < 40; ++sidx) {
        SynthModel m{2 + int(mix(uint64_t(sidx)) % 40), sidx % 3 == 0 ? 0.3 : 2.0, 0};
        SamplerParams sp{sidx % 7 == 6 ? 0.f : 1.f, 1.f, 0.005f};
        std::vector<int32_t> prompt{int32_t(sidx % m.V)};
        const uint64_t ds = mix(uint64_t(sidx) + 77), vs = mix(uint64_t(sidx) + 88);
        UnifiedSynth u(m, sp, ds);
        MtpDecoder a(static_cast<SpecSession&>(u), m.V, vs);
        SynthDrafter dr(m, sp, ds);
        SynthTarget tg(m, sp);
        MtpDecoder b(dr, tg, m.V, vs);
        std::vector<int32_t> sa = prompt, sb = prompt;
        while (sa.size() < 40) a.step(sa);
        while (sb.size() < 40) b.step(sb);
        const bool ok = sa == sb && a.stats().steps == b.stats().steps && a.stats().accepted == b.stats().accepted &&
                        u.tc == a.stats().steps && u.dc == a.stats().steps && u.order_ok;
        CHECK(ok);
        same += ok;
    }
    std::printf("    40/40 runs: SpecSession& == (DraftProvider&, TargetVerifier&) halves: %d; each hook once/step, target first\n", same);
}

// ---- integration: decode loop with real caches + the rollback contract ------------------
// A mock target that writes KV/indexer rows keyed by (position, input token) and advances
// a GDP "state" (a hash chain) per input token, following mtp.hpp's rollback contract.
class CachedTarget : public TargetVerifier {
public:
    static constexpr int kL = 2;
    CachedTarget(const SynthModel& m, SamplerParams sp)
        : m_(m), sp_(sp), kv_({kL, 1, 512, 1, 256}), ix_({kL, 1, 512, 1, 128}),
          gdp_({kL, 2, GdpShape{1, 2, 2, 1, 2}}) {}

    static void kv_row(uint8_t* dst, size_t n, int layer, int64_t pos, int32_t tok, int plane) {
        fill_row(dst, n, rkey(uint64_t(plane), uint64_t(layer), uint64_t(pos), uint64_t(uint32_t(tok))));
    }
    void forward(const int32_t* toks, int64_t n) {  // inputs at positions [len, len+n)
        for (int l = 0; l < kL; ++l) {
            KVSpan s = kv_.reserve(l, 0, n);
            IndexerSpan is = ix_.reserve(l, 0, n);
            for (int64_t i = 0; i < n; ++i) {
                kv_row(s.k + size_t(i) * s.row_bytes, s.row_bytes, l, s.begin + i, toks[i], 0);
                kv_row(s.v + size_t(i) * s.row_bytes, s.row_bytes, l, s.begin + i, toks[i], 1);
                kv_row(is.key + size_t(i) * is.key_row_bytes, is.key_row_bytes, l, is.begin + i, toks[i], 2);
                is.scale[i] = float(is.begin + i);
            }
        }
        for (int64_t i = 0; i < n; ++i) gdp_advance(0, toks[i]);
    }
    void gdp_advance(int slot, int32_t tok) {
        for (int l = 0; l < kL; ++l) {
            uint64_t h;
            std::memcpy(&h, gdp_.block(slot, l), 8);
            h = mix(h ^ (uint64_t(uint32_t(tok)) * 0x100000001B3ull) ^ uint64_t(l));
            std::memcpy(gdp_.block(slot, l), &h, 8);
            gdp_.conv_v(slot, l)[0] += 1.f;  // token count, so the conv region rolls back too
        }
    }
    void prefill(const std::vector<int32_t>& prompt, int64_t chunk) {
        for (const TokenRange& r : chunk_ranges(0, int64_t(prompt.size()) - 1, chunk))
            forward(prompt.data() + r.begin, r.n());
    }
    void verify(const std::vector<int32_t>& seq, const DraftProposal& d, const float** p_out) override {
        const int64_t L = int64_t(seq.size());
        invariant_ok_ &= kv_.seq_len(0) == L - 1 && ix_.seq_len(0) == L - 1;
        gdp_.copy(0, 1);  // snapshot
        int32_t in[kMtpDepth + 1] = {seq.back()};
        for (int i = 0; i < d.n; ++i) in[i + 1] = d.tokens[i];
        forward(in, d.n + 1);
        std::vector<int32_t> s = seq;
        for (int i = 0; i <= d.n; ++i) {
            p_[i] = probs_of(m_.target_logits(SynthModel::hash(s, s.size())), sp_);
            p_out[i] = p_[i].data();
            if (i < d.n) s.push_back(d.tokens[i]);
        }
    }
    void commit_target(const std::vector<int32_t>& seq_after, const VerifyResult& r) override {
        const int64_t L_old = int64_t(seq_after.size()) - r.n_tokens;
        const int64_t keep = L_old + r.n_accepted;  // rows L_old-1 .. L_old-1+k stay
        kv_.truncate(0, keep);
        ix_.truncate(0, keep);
        if (!r.all_accepted) {
            gdp_.copy(1, 0);
            for (int64_t i = 0; i <= r.n_accepted; ++i) gdp_advance(0, seq_after[size_t(L_old - 1 + i)]);
        }
        ++rollbacks_ ;
        rejected_rows_ += uint64_t(r.n_drafted - r.n_accepted);
    }

    // Caches must equal a fresh sequential prefill of seq[0 .. n-1).
    bool consistent(const std::vector<int32_t>& seq) {
        const int64_t n = int64_t(seq.size()) - 1;
        if (kv_.seq_len(0) != n || ix_.seq_len(0) != n) return false;
        std::vector<uint8_t> row(256);
        for (int l = 0; l < kL; ++l) {
            KVView v = kv_.view(l, 0, {0, n});
            IndexerView iv = ix_.view(l, 0, {0, n});
            for (int64_t t = 0; t < n; ++t) {
                kv_row(row.data(), 256, l, t, seq[size_t(t)], 0);
                if (std::memcmp(v.k + size_t(t) * 256, row.data(), 256)) return false;
                kv_row(row.data(), 256, l, t, seq[size_t(t)], 1);
                if (std::memcmp(v.v + size_t(t) * 256, row.data(), 256)) return false;
                kv_row(row.data(), 128, l, t, seq[size_t(t)], 2);
                if (std::memcmp(iv.key + size_t(t) * 128, row.data(), 128) || iv.scale[t] != float(t)) return false;
            }
        }
        // GDP: replay into the scratch slot from zero and compare whole blocks.
        gdp_.reset(1);
        for (int64_t t = 0; t < n; ++t) gdp_advance(1, seq[size_t(t)]);
        for (int l = 0; l < kL; ++l)
            if (std::memcmp(gdp_.block(0, l), gdp_.block(1, l), gdp_.shape().layer_bytes())) return false;
        return true;
    }
    bool invariant_ok_ = true;
    uint64_t rollbacks_ = 0, rejected_rows_ = 0;

private:
    const SynthModel& m_;
    SamplerParams sp_;
    KVCache kv_;
    IndexerCache ix_;
    GdpStateStore gdp_;
    std::vector<float> p_[kMtpDepth + 1];
};

static void test_mtp_cache_rollback() {
    int ok = 0, total = 0;
    uint64_t rejected = 0;
    for (int sidx = 0; sidx < 20; ++sidx) {
        SynthModel m{16, sidx % 2 ? 0.5 : 3.0, sidx % 5 == 4 ? 2 : 0};
        SamplerParams sp{1.f, 1.f, 0.005f};
        std::vector<int32_t> seq;
        for (int i = 0; i < 17 + sidx; ++i) seq.push_back(int32_t(mix(uint64_t(sidx * 100 + i)) % 16));
        CachedTarget tgt(m, sp);
        tgt.prefill(seq, 1 + sidx % 8);
        SynthDrafter dr(m, sp, uint64_t(sidx) + 1);
        MtpDecoder dec(dr, tgt, m.V, uint64_t(sidx) + 9);
        bool consistent_each = true;
        while (seq.size() < 200) {
            dec.step(seq);
            if (seq.size() % 4 == 0) consistent_each &= tgt.consistent(seq);
        }
        bool good = consistent_each && tgt.consistent(seq) && tgt.invariant_ok_;
        CHECK(good);
        ok += good;
        ++total;
        rejected += tgt.rejected_rows_;
    }
    std::printf("    %d/%d decodes: KV + indexer rows and GDP state == sequential prefill of the "
                "accepted sequence (%llu rejected draft rows rolled back)\n",
                ok, total, (unsigned long long)rejected);
    CHECK(rejected > 100);
}

int main() {
    std::printf("== kvcache ==\n");
    run("KV append/view roundtrip T=1", [] { test_kv_roundtrip(1); });
    run("KV append/view roundtrip T=1024", [] { test_kv_roundtrip(1024); });
    run("KV append/view roundtrip T=8192", [] { test_kv_roundtrip(8192); });
    run("KV chunked prefill == single append (T=1,1024,8192)", test_kv_chunked_prefill);
    run("KV slot isolation (interleave, overflow, truncate, reset)", test_kv_slot_isolation);
    run("KV cursor semantics, bounds errors, page alignment", test_kv_cursor_semantics);
    run("indexer cache roundtrip/chunked/isolation (k_heads 1,4)", test_indexer_cache);
    run("GDP state layout contract + snapshot/restore/reset", test_gdp_state);
    run("capacity accounting vs design-notes ladder", test_capacity_ladder);
    std::printf("== sampler ==\n");
    run("Rng xoshiro256** known-answer (python reference)", test_rng_known_answer);
    run("sampler determinism (V=262144 + small V, reseed)", test_sampler_determinism);
    run("sampler distributions (uniform/peaked/tied/equal/single)", test_sampler_distributions);
    run("sampler fast path == plain implementation, bit for bit", test_sampler_fastpath);
    std::printf("== mtp ==\n");
    run("speculative_verify == brute force (200 synthetic steps)", test_mtp_verify_vs_bruteforce);
    run("MtpDecoder == brute-force loop (200 sequences) + stats", test_mtp_decoder_vs_bruteforce);
    run("MtpStats counters (hand-computed)", test_mtp_stats_counters);
    run("unified SpecSession == composed halves; hooks once/step", test_unified_session);
    run("speculative output distribution == target (statistical)", test_mtp_distribution);
    run("decode loop + KV/indexer truncate + GDP snapshot rollback", test_mtp_cache_rollback);
    std::printf("%d/%d tests passed, %d checks, %d failed\n", g_tests - g_tests_failed, g_tests, g_checks, g_fail);
    return g_fail ? 1 : 0;
}
