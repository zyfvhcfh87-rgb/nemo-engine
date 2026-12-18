// Dense int8 / fp8 wide-matvec probe (dense-wide round). Synthetic weights laid out like the
// real decode step (32 GDP layers, 28 latent pairs, 8 DSA + indexer, 28 shared experts, 4 dense
// FFN), each matrix distinct (pools >> SLC), dispatched back to back in ONE serial compute
// encoder exactly like the engine's deferred (kernel events off) path; GPU time from the
// command buffer. No model, no real weights.
//
//   clang++ -std=c++17 -O2 -fobjc-arc tools/densewide_probe.mm -framework Foundation -framework Metal -o build/densewide_probe
//   build/densewide_probe [repo root] [reps]
//
// Reports per pass (ms) and per dispatch (us, GB/s): current kernels, 2/4-row variants,
// grouped (one dispatch for the matrices that share an input), load-only ceilings, and the
// fixed per-dispatch cost (tiny / empty kernels). Bitwise checks of every variant's output
// against the current kernel on the same data.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

struct DenseParams { uint32_t rows, cols, n, s_rows, s_cols; };
struct ProbeEntry { DenseParams p; uint32_t dt; uint64_t w, s, y; uint32_t tg0, pad; };
static_assert(sizeof(ProbeEntry) == 56, "ProbeEntry layout");
struct ProbeGroupParams { uint32_t n_entries; };

static double med(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static id<MTLLibrary> lib;
static std::map<std::string, id<MTLComputePipelineState>> psos;

static id<MTLComputePipelineState> pso(const std::string& name) {
    auto it = psos.find(name);
    if (it != psos.end()) return it->second;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!fn) { std::fprintf(stderr, "no kernel %s\n", name.c_str()); std::exit(1); }
    NSError* e = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
    if (!p) { std::fprintf(stderr, "pso %s\n", name.c_str()); std::exit(1); }
    return psos[name] = p;
}

struct Mat { int rows, cols; bool f8; size_t w, s; size_t y; };   // offsets in the pool / Y (floats)

struct Pool {
    id<MTLBuffer> buf;
    std::vector<Mat> mats;
};

static size_t g_yrows = 0;
static std::mt19937 rng(11);

// mats: list of (rows, cols); fp8 scale per 32 cols, i8 per 128 cols.
static Pool make_pool(const std::vector<std::pair<int, int>>& shapes, bool f8) {
    Pool P;
    size_t off = 0;
    auto al = [](size_t b) { return (b + 255) / 256 * 256; };
    for (auto [r, c] : shapes) {
        Mat m{r, c, f8, 0, 0, 0};
        m.w = off;
        off += al(size_t(r) * size_t(c));
        m.s = off;
        off += al(size_t(r) * size_t(c / (f8 ? 32 : 128)) * 4);
        m.y = g_yrows;
        g_yrows += (size_t(r) + 63) / 64 * 64;
        P.mats.push_back(m);
    }
    P.buf = [dev newBufferWithLength:off options:MTLResourceStorageModeShared];
    uint8_t* b = (uint8_t*)P.buf.contents;
    std::uniform_real_distribution<float> ud(0.5f, 1.5f);
    for (const Mat& m : P.mats) {
        const size_t n = size_t(m.rows) * size_t(m.cols);
        uint32_t* w32 = (uint32_t*)(b + m.w);
        for (size_t j = 0; j < n / 4; ++j) {
            uint32_t v = rng();
            if (f8) {   // keep codes finite: no 0x7f / 0xff
                for (int k = 0; k < 4; ++k)
                    if (((v >> (8 * k)) & 0x7f) == 0x7f) v &= ~(1u << (8 * k));
            } else {    // int8 codes in [-127, 127]
                for (int k = 0; k < 4; ++k)
                    if (((v >> (8 * k)) & 0xff) == 0x80) v ^= (1u << (8 * k));
            }
            w32[j] = v;
        }
        float* s = (float*)(b + m.s);
        const size_t ns = size_t(m.rows) * size_t(m.cols / (f8 ? 32 : 128));
        for (size_t j = 0; j < ns; ++j) s[j] = f8 ? std::ldexp(1.f, int(rng() % 8) - 14) : ud(rng) * 1e-3f;
    }
    return P;
}

static id<MTLBuffer> X, YA, YB;
static size_t x_off(int cols) {   // floats: one x per width
    switch (cols) {
        case 3072: return 0;
        case 1536: return 4096;
        case 4096: return 8192;
        case 768: return 12288;
        case 12288: return 16384;
    }
    std::fprintf(stderr, "no x for %d\n", cols);
    std::exit(1);
}

struct Op {
    std::string k;     // kernel
    int R = 1;         // rows per simdgroup
    int nsg = 8;
    const Pool* P = nullptr;
    std::vector<const Mat*> ms;   // > 1: grouped
    bool load_only = false;
    int fixed_tg = 0;   // > 0: persistent kernels, this many threadgroups
};

static void encode(id<MTLComputeCommandEncoder> e, const Op& o, id<MTLBuffer> Y) {
    [e setComputePipelineState:pso(o.k)];
    if (o.k == "probe_empty") {
        [e setBuffer:Y offset:0 atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return;
    }
    if (o.ms.size() == 1 || o.k.find("group") == std::string::npos) {
        const Mat& m = *o.ms[0];
        const DenseParams p{uint32_t(m.rows), uint32_t(m.cols), 1u, uint32_t(m.rows), uint32_t(m.cols / (m.f8 ? 32 : 128))};
        [e setBuffer:o.P->buf offset:m.w atIndex:0];
        [e setBuffer:o.P->buf offset:m.s atIndex:1];
        [e setBuffer:X offset:x_off(m.cols) * 4 atIndex:2];
        [e setBuffer:Y offset:m.y * 4 atIndex:3];
        [e setBytes:&p length:sizeof p atIndex:4];
        const uint32_t per = uint32_t(o.nsg * o.R);
        const uint32_t ntg = o.fixed_tg > 0 ? std::min<uint32_t>(uint32_t(o.fixed_tg), (m.rows + per - 1) / per) : (m.rows + per - 1) / per;
        [e dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * o.nsg, 1, 1)];
        return;
    }
    std::vector<ProbeEntry> tab;
    uint32_t tg = 0;
    const uint32_t per = uint32_t(o.nsg * o.R);
    for (const Mat* m : o.ms) {
        ProbeEntry pe{};
        pe.p = DenseParams{uint32_t(m->rows), uint32_t(m->cols), 1u, uint32_t(m->rows), uint32_t(m->cols / (m->f8 ? 32 : 128))};
        pe.dt = m->f8 ? 1 : 0;
        pe.w = m->w;
        pe.s = m->s;
        pe.y = m->y;
        pe.tg0 = tg;
        tg += o.fixed_tg > 0 ? uint32_t(m->rows) : (m->rows + per - 1) / per;   // persistent: first global row
        tab.push_back(pe);
    }
    const ProbeGroupParams gp{uint32_t(tab.size())};
    [e setBuffer:o.P->buf offset:0 atIndex:0];
    [e setBuffer:o.P->buf offset:0 atIndex:1];
    [e setBuffer:X offset:x_off(o.ms[0]->cols) * 4 atIndex:2];
    [e setBuffer:Y offset:0 atIndex:3];
    [e setBytes:&gp length:sizeof gp atIndex:4];
    [e setBytes:tab.data() length:tab.size() * sizeof(ProbeEntry) atIndex:5];
    const uint32_t ntg = o.fixed_tg > 0 ? std::min<uint32_t>(uint32_t(o.fixed_tg), (tg + per - 1) / per) : tg;
    [e dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * o.nsg, 1, 1)];
}

static size_t pass_bytes(const std::vector<Op>& ops) {
    size_t b = 0;
    for (const Op& o : ops)
        for (const Mat* m : o.ms) b += size_t(m->rows) * size_t(m->cols) + size_t(m->rows) * size_t(m->cols / (m->f8 ? 32 : 128)) * 4;
    return b;
}

// One command buffer, the pass encoded `rep` times back to back (>= ~600 MB of weight
// traffic, >= 4 reps) so the GPU stays clocked up; ms per pass.
static double run_pass(const std::vector<Op>& ops, id<MTLBuffer> Y, int rep = 0) {
    if (rep <= 0) {
        const size_t b = std::max<size_t>(1, pass_bytes(ops));
        rep = int(std::max<size_t>(4, std::min<size_t>(64, (size_t(600) << 20) / b + 1)));
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        for (int r = 0; r < rep; ++r)
            for (const Op& o : ops) encode(e, o, Y);
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / rep;
    }
}

static bool same_out(const std::vector<Op>& ops) {
    for (const Op& o : ops)
        for (const Mat* m : o.ms)
            if (std::memcmp((float*)YA.contents + m->y, (float*)YB.contents + m->y, size_t(m->rows) * 4)) return false;
    return true;
}

static int g_reps = 9;

// Interleaved medians of several pass variants; prints ms/pass, us per dispatch, GB/s, and
// bitwise vs the first variant (load-only / empty variants skipped).
static void compare(const char* title, const std::vector<std::pair<std::string, std::vector<Op>>>& vs) {
    std::vector<std::vector<double>> t(vs.size());
    for (size_t i = 0; i < vs.size(); ++i) (void)run_pass(vs[i].second, i == 0 ? YA : YB);
    for (int r = 0; r < g_reps; ++r)
        for (size_t i = 0; i < vs.size(); ++i) t[i].push_back(run_pass(vs[i].second, YB));
    std::printf("-- %s\n", title);
    (void)run_pass(vs[0].second, YA, 1);
    for (size_t i = 0; i < vs.size(); ++i) {
        const auto& ops = vs[i].second;
        const double ms = med(t[i]);
        const size_t b = pass_bytes(ops);
        std::memset(YB.contents, 0, YB.length);
        (void)run_pass(ops, YB, 1);
        const bool lo = ops[0].load_only || ops[0].k == "probe_empty";
        std::printf("   %-28s %8.3f ms  %4zu disp  %7.2f us/disp  %6.0f GB/s  %s\n", vs[i].first.c_str(), ms, ops.size(),
                    ms * 1e3 / double(ops.size()), b > 0 ? double(b) / (ms * 1e6) : 0.0,
                    i == 0 || lo ? "" : (same_out(ops) ? "BITWISE" : "DIFF"));
    }
}

static std::vector<Op> each(const Pool& P, const std::vector<size_t>& idx, const std::string& k, int R = 1, int nsg = 8) {
    std::vector<Op> ops;
    for (size_t i : idx) {
        Op o;
        o.k = k;
        o.R = R;
        o.nsg = nsg;
        o.P = &P;
        o.ms = {&P.mats[i]};
        o.load_only = k == "probe_load_only";
        ops.push_back(o);
    }
    return ops;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        const std::string root = argc > 1 ? argv[1] : ".";
        if (argc > 2) g_reps = std::atoi(argv[2]);
        std::stringstream ss;
        for (const char* f : {"/kernels/backend/backend_kernels.metal", "/tools/densewide_probe_kernels.metal"}) {
            std::ifstream in(root + f);
            if (!in) { std::fprintf(stderr, "cannot read %s%s\n", root.c_str(), f); return 1; }
            ss << in.rdbuf() << "\n";
        }
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        NSError* err = nil;
        lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:ss.str().c_str()] options:opts error:&err];
        if (!lib) { std::fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String); return 1; }
        std::printf("device %s\n", dev.name.UTF8String);

        // ---- pools (real decode-step shapes)
        std::vector<std::pair<int, int>> gdp, lat, idx, dsa, sh, dff;
        for (int l = 0; l < 32; ++l)
            for (auto s : std::vector<std::pair<int, int>>{{3072, 3072}, {9216, 3072}, {4608, 3072}, {72, 3072}, {24, 3072},
                                                           {1536, 3072}, {3072, 1536}})
                gdp.push_back(s);
        for (int l = 0; l < 28; ++l) { lat.push_back({768, 3072}); lat.push_back({3072, 768}); }
        for (int l = 0; l < 8; ++l) { idx.push_back({128, 3072}); idx.push_back({4, 3072}); }
        for (int l = 0; l < 8; ++l)
            for (auto s : std::vector<std::pair<int, int>>{{4096, 3072}, {256, 3072}, {256, 3072}, {3072, 4096}, {512, 3072}})
                dsa.push_back(s);
        for (int l = 0; l < 28; ++l) { sh.push_back({4096, 3072}); sh.push_back({3072, 4096}); }
        for (int l = 0; l < 4; ++l) { dff.push_back({12288, 3072}); dff.push_back({3072, 12288}); }
        const Pool G = make_pool(gdp, false), L = make_pool(lat, false), I = make_pool(idx, false);
        const Pool D = make_pool(dsa, true), SH = make_pool(sh, true), DF = make_pool(dff, true);
        X = [dev newBufferWithLength:(16384 + 12288) * 4 options:MTLResourceStorageModeShared];
        {
            std::normal_distribution<float> nd(0.f, 1.f);
            float* x = (float*)X.contents;
            for (size_t j = 0; j < 16384 + 12288; ++j) x[j] = nd(rng);
        }
        YA = [dev newBufferWithLength:g_yrows * 4 + 4096 options:MTLResourceStorageModeShared];
        YB = [dev newBufferWithLength:g_yrows * 4 + 4096 options:MTLResourceStorageModeShared];
        std::printf("pools: gdp %.0f MB, latent %.0f, idx %.1f, dsa %.0f, shared %.0f, dense ffn %.0f\n", G.buf.length / 1e6,
                    L.buf.length / 1e6, I.buf.length / 1e6, D.buf.length / 1e6, SH.buf.length / 1e6, DF.buf.length / 1e6);

        {   // clock the GPU up: ~1 s of streaming before any measurement
            std::vector<Op> warm;
            for (size_t i = 0; i < G.mats.size(); ++i) {
                Op o; o.k = "dense_matvec_i8_wide_t1"; o.P = &G; o.ms = {&G.mats[i]}; warm.push_back(o);
            }
            const auto t0 = [NSDate date];
            while (-[t0 timeIntervalSinceNow] < 1.0) (void)run_pass(warm, YB, 4);
        }
        auto sel = [](int n, int per, std::vector<int> ks) {
            std::vector<size_t> v;
            for (int l = 0; l < n; ++l)
                for (int k : ks) v.push_back(size_t(l * per + k));
            return v;
        };
        // ---- fixed per-dispatch cost
        {
            std::vector<Op> empty(256), tiny;
            for (Op& o : empty) { o.k = "probe_empty"; o.P = &I; o.ms = {&I.mats[1]}; }
            for (int r = 0; r < 32; ++r) {
                auto t = each(I, sel(8, 2, {1}), "dense_matvec_i8_wide_t1");
                tiny.insert(tiny.end(), t.begin(), t.end());
            }
            compare("fixed cost: 256 dispatches", {{"empty kernel", empty}, {"i8 wide 4x3072", tiny}});
        }
        // ---- per shape, current vs variants vs load-only
        const char* gnames[] = {"wq 3072", "wk 9216", "wv 4608", "beta 72", "decay 24", "z 1536", "wo 3072x1536"};
        for (int k = 0; k < 7; ++k) {
            const auto ix = sel(32, 7, {k});
            char t[96];
            std::snprintf(t, sizeof t, "gdp %s x32", gnames[k]);
            compare(t, {{"i8 wide (current)", each(G, ix, "dense_matvec_i8_wide_t1")},
                        {"i8 r2 nsg8", each(G, ix, "probe_i8_r2", 2, 8)},
                        {"i8 r2 nsg4", each(G, ix, "probe_i8_r2", 2, 4)},
                        {"i8 r4 nsg4", each(G, ix, "probe_i8_r4", 4, 4)},
                        {"load-only", each(G, ix, "probe_load_only")}});
        }
        // ---- GDP layer: 6 x_in projections + wo
        {
            std::vector<Op> cur = each(G, sel(32, 7, {0, 1, 2, 3, 4, 5, 6}), "dense_matvec_i8_wide_t1");
            auto grp = [&](const char* k, int R, const char* wok, int woR) {
                std::vector<Op> ops;
                for (int l = 0; l < 32; ++l) {
                    Op o;
                    o.k = k;
                    o.R = R;
                    o.P = &G;
                    for (int j = 0; j < 6; ++j) o.ms.push_back(&G.mats[size_t(l * 7 + j)]);
                    // largest first: the small gates ride the tail
                    std::sort(o.ms.begin(), o.ms.end(), [](const Mat* a, const Mat* b) { return a->rows > b->rows; });
                    ops.push_back(o);
                    auto w = each(G, {size_t(l * 7 + 6)}, wok, woR);
                    ops.push_back(w[0]);
                }
                return ops;
            };
            compare("GDP step (32 layers x 7 mats)", {{"current 7 disp/layer", cur},
                                                      {"group r1 + wo", grp("probe_group_r1", 1, "dense_matvec_i8_wide_t1", 1)},
                                                      {"group r2 + wo r2", grp("probe_group_r2", 2, "probe_i8_r2", 2)},
                                                      {"load-only 7/layer", each(G, sel(32, 7, {0, 1, 2, 3, 4, 5, 6}), "probe_load_only")}});
        }
        // ---- persistent grids (tail trimming)
        {
            auto grp = [&](const char* k, int fixed, const char* wok) {
                std::vector<Op> ops;
                for (int l = 0; l < 32; ++l) {
                    Op o;
                    o.k = k;
                    o.P = &G;
                    o.fixed_tg = fixed;
                    for (int j = 0; j < 6; ++j) o.ms.push_back(&G.mats[size_t(l * 7 + j)]);
                    ops.push_back(o);
                    auto w = each(G, {size_t(l * 7 + 6)}, wok);
                    w[0].fixed_tg = fixed;
                    ops.push_back(w[0]);
                }
                return ops;
            };
            compare("GDP step: persistent grids", {{"group r1 + wo", grp("probe_group_r1", 0, "dense_matvec_i8_wide_t1")},
                                                   {"persist 80 TG", grp("probe_group_persist", 80, "probe_i8_persist")},
                                                   {"persist 160 TG", grp("probe_group_persist", 160, "probe_i8_persist")},
                                                   {"persist 320 TG", grp("probe_group_persist", 320, "probe_i8_persist")},
                                                   {"persist 640 TG", grp("probe_group_persist", 640, "probe_i8_persist")}});
            auto fp = [&](const Pool& P, std::vector<size_t> ix, const char* k, int fixed) {
                auto v = each(P, ix, k);
                for (Op& o : v) o.fixed_tg = fixed;
                return v;
            };
            const auto sh_ix = sel(28, 2, {0, 1});
            compare("shared w1+w2 x28: persistent", {{"current", fp(SH, sh_ix, "dense_matvec_fp8_wide_t1", 0)},
                                                     {"persist 80", fp(SH, sh_ix, "probe_fp8_persist", 80)},
                                                     {"persist 160", fp(SH, sh_ix, "probe_fp8_persist", 160)},
                                                     {"persist 320", fp(SH, sh_ix, "probe_fp8_persist", 320)}});
        }
        // ---- latent + idx
        compare("latent down 768x3072 x28", {{"current", each(L, sel(28, 2, {0}), "dense_matvec_i8_wide_t1")},
                                              {"r2 nsg8", each(L, sel(28, 2, {0}), "probe_i8_r2", 2)},
                                              {"load-only", each(L, sel(28, 2, {0}), "probe_load_only")}});
        compare("latent up 3072x768 x28", {{"current", each(L, sel(28, 2, {1}), "dense_matvec_i8_wide_t1")},
                                            {"r2 nsg8", each(L, sel(28, 2, {1}), "probe_i8_r2", 2)},
                                            {"load-only", each(L, sel(28, 2, {1}), "probe_load_only")}});
        // ---- fp8 shapes
        struct F { const char* t; const Pool* P; int n, per, k; } fs[] = {
            {"dsa wq 4096x3072 x8", &D, 8, 5, 0},      {"dsa wk 256x3072 x8", &D, 8, 5, 1},
            {"dsa wo 3072x4096 x8", &D, 8, 5, 3},      {"idx wq_b 512x3072 x8", &D, 8, 5, 4},
            {"shared w1 4096x3072 x28", &SH, 28, 2, 0}, {"shared w2 3072x4096 x28", &SH, 28, 2, 1},
            {"ffn w1 12288x3072 x4", &DF, 4, 2, 0},     {"ffn w2 3072x12288 x4", &DF, 4, 2, 1}};
        for (const F& f : fs) {
            const auto ix = sel(f.n, f.per, {f.k});
            compare(f.t, {{"fp8 wide (current)", each(*f.P, ix, "dense_matvec_fp8_wide_t1")},
                          {"fp8 r2 nsg8", each(*f.P, ix, "probe_fp8_r2", 2, 8)},
                          {"fp8 r2 nsg4", each(*f.P, ix, "probe_fp8_r2", 2, 4)},
                          {"fp8 r4 nsg4", each(*f.P, ix, "probe_fp8_r4", 4, 4)},
                          {"load-only", each(*f.P, ix, "probe_load_only")}});
        }
        // ---- DSA x_in group (wq + wk + wv)
        {
            std::vector<Op> cur = each(D, sel(8, 5, {0, 1, 2}), "dense_matvec_fp8_wide_t1");
            std::vector<Op> g1, g2;
            for (int l = 0; l < 8; ++l) {
                Op o;
                o.k = "probe_group_r1";
                o.P = &D;
                for (int j = 0; j < 3; ++j) o.ms.push_back(&D.mats[size_t(l * 5 + j)]);
                g1.push_back(o);
                o.k = "probe_group_r2";
                o.R = 2;
                g2.push_back(o);
            }
            compare("DSA wq+wk+wv x8", {{"current 3 disp/layer", cur}, {"group r1", g1}, {"group r2", g2}});
        }
        // ---- full fp8 decode step (104 dispatches)
        {
            std::vector<Op> cur, r2;
            for (int l = 0; l < 8; ++l)
                for (int j : {0, 1, 2, 4, 3}) {
                    auto a = each(D, {size_t(l * 5 + j)}, "dense_matvec_fp8_wide_t1");
                    auto b = each(D, {size_t(l * 5 + j)}, "probe_fp8_r2", 2);
                    cur.push_back(a[0]);
                    r2.push_back(b[0]);
                }
            for (int l = 0; l < 28; ++l)
                for (int j : {0, 1}) {
                    cur.push_back(each(SH, {size_t(l * 2 + j)}, "dense_matvec_fp8_wide_t1")[0]);
                    r2.push_back(each(SH, {size_t(l * 2 + j)}, "probe_fp8_r2", 2)[0]);
                }
            for (int l = 0; l < 4; ++l)
                for (int j : {0, 1}) {
                    cur.push_back(each(DF, {size_t(l * 2 + j)}, "dense_matvec_fp8_wide_t1")[0]);
                    r2.push_back(each(DF, {size_t(l * 2 + j)}, "probe_fp8_r2", 2)[0]);
                }
            compare("fp8 decode step (104 dispatches)", {{"current", cur}, {"r2 nsg8", r2}});
        }
    }
    return 0;
}
