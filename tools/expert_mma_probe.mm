// Routed-expert prefill probe (perf-expert-mma round, docs/reports/REPORT-perf-expert-mma.md).
// Synthetic only: a ~1 GB pool of MXFP4 expert spans in the real layout (3,342,336 B: w1 [4096,768],
// w2 [768,4096] + ue8m0 scales), synthetic latent activations, synthetic routing. No model, no
// real weights.
//
//   clang++ -std=c++17 -O2 -fobjc-arc tools/expert_mma_probe.mm -framework Foundation -framework Metal \
//       -o build/expert_mma_probe
//   build/expert_mma_probe [repo root] [--n 64] [--union U] [--layers 28] [--reps 11] [--spans 300]
//                          [--flat] [--alpha A] [--hot S] [--sweep] [--variants] [--check] [--seed S]
//
// Measures one MoE prefill "chunk" = 28 layers x one experts() op each (w1 -> ffn_act -> w2), all
// in one command buffer / one serial encoder (like a deferred forward without the router waits):
//   base  the production SIMD path: mxfp4_matvec_f32_grouped{,_t2,_t4} + ffn_act (backend_metal.mm
//         experts(): tiles of <= 8 calls of one expert, one simdgroup per row)
//   mma   kernels/mxfp4/mxfp4_mma_kernels.metal: tiles of <= TM calls of one expert, 128-row tiles,
//         bf16 W (exact dequant) x fp16 x on the tensor units; ffn_act fused into the w1 store
// Routing: per layer, every token picks top_k = 10 distinct experts of 512 by Gumbel-top-k over a
// Zipf popularity (exponent fitted to --union, the mean distinct experts per layer: bench 127,
// live real text 163). Calls are expert-major / token-ascending, exactly NemoModel::moe_finish.
// --flat:     instead, uniform over a hot set of S experts (S fitted to --union): the flattest
//             group-size distribution for a given union (a lower bound for the tensor-unit route).
// --alpha A / --hot S: fix the Zipf exponent / the flat hot-set size instead of fitting --union
//             (to vary --n at a fixed routing skew: the threshold sweep of the report).
// --sweep:    uniform tiles, G experts x t tokens per layer (t = 1 .. 64): per-expert cost curve.
// --variants: tile-shape sweep of the probe-only kernels (EMMA_PROBE_VARIANTS).
// --check:    numerics vs an exact double reference (subset of calls), base vs mma, and the
//             per-call independence property (a call's bits do not depend on its tile-mates).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

struct GroupedMatvecParams { uint32_t N, K, n_tiles; };
struct GroupTile { uint64_t w, s; uint32_t c0, n; };
struct CallXY { uint64_t x, y; };
struct ActParams { uint32_t n; float c; };
struct ExpMmaParams { uint32_t N, K, n_tiles, act; float clamp; };
static_assert(sizeof(GroupTile) == 24, "GroupTile");

static constexpr uint64_t kSpan = 3342336;
static constexpr uint64_t kW1 = 0, kW1S = 1572864, kW2 = 1671168, kW2S = 3244032;
static constexpr uint32_t H = 4096, L = 768;
static constexpr float kClamp = 16.f;

static double med(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
static std::string slurp(const std::string& p) {
    std::ifstream f(p);
    if (!f) { std::fprintf(stderr, "cannot read %s\n", p.c_str()); std::exit(1); }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// One experts() op: calls (expert span index per call, token per call), expert-major.
struct Op {
    std::vector<uint32_t> span;   // per call: pool span index
    std::vector<uint32_t> tok;    // per call: x row (token)
    int uni = 0;                  // distinct experts
};

// e2m1 / e8m0 host decode (mxfp4_ref.py)
static const float kE2M1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
static double wval(const uint8_t* span, uint64_t woff, uint64_t soff, uint32_t K, uint32_t r, uint32_t k) {
    const uint8_t b = span[woff + uint64_t(r) * (K / 2) + k / 2];
    const int code = (k & 1) ? (b >> 4) : (b & 15);
    const int s = span[soff + uint64_t(r) * (K / 32) + k / 32];
    return double(kE2M1[code]) * std::ldexp(1.0, s - 127);
}
static double act_d(double x) {
    const double y = kClamp * std::tanh(x / kClamp);
    const double r = std::max(y, 0.0);
    return r * r;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string root = ".";
        int n = 64, layers = 28, reps = 11, spans = 300, seed = 1;
        double target_union = 163, alpha_fixed = 0;
        int hot_fixed = 0;
        bool sweep = false, variants = false, check = false, flat = false;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto nexti = [&]() { return i + 1 < argc ? std::atoi(argv[++i]) : 0; };
            if (a == "--n") n = nexti();
            else if (a == "--union") target_union = nexti();
            else if (a == "--layers") layers = nexti();
            else if (a == "--reps") reps = nexti();
            else if (a == "--spans") spans = nexti();
            else if (a == "--seed") seed = nexti();
            else if (a == "--sweep") sweep = true;
            else if (a == "--variants") variants = true;
            else if (a == "--check") check = true;
            else if (a == "--flat") flat = true;
            else if (a == "--alpha") alpha_fixed = std::atof(i + 1 < argc ? argv[++i] : "0");
            else if (a == "--hot") { hot_fixed = nexti(); flat = true; }
            else root = a;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { std::fprintf(stderr, "no Metal device\n"); return 1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        auto compile = [&](const std::string& src, bool v4) {
            MTLCompileOptions* o = [MTLCompileOptions new];
            o.mathMode = MTLMathModeSafe;
            if (v4) {
                if (@available(macOS 26.0, *)) o.languageVersion = MTLLanguageVersion4_0;
            }
            NSError* err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:@(src.c_str()) options:o error:&err];
            if (!lib) { std::fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String); std::exit(1); }
            return lib;
        };
        id<MTLLibrary> simd = compile(slurp(root + "/kernels/mxfp4/mxfp4_kernels.metal"), false);
        id<MTLLibrary> glue = compile(slurp(root + "/kernels/backend/backend_kernels.metal"), false);
        id<MTLLibrary> mma = compile("#define EMMA_PROBE_VARIANTS 1\n" + slurp(root + "/kernels/mxfp4/mxfp4_mma_kernels.metal"), true);
        std::map<std::string, id<MTLComputePipelineState>> pso;
        auto P = [&](id<MTLLibrary> lib, const std::string& name) {
            auto it = pso.find(name);
            if (it != pso.end()) return it->second;
            id<MTLFunction> fn = [lib newFunctionWithName:@(name.c_str())];
            if (!fn) { std::fprintf(stderr, "no kernel %s\n", name.c_str()); std::exit(1); }
            NSError* e = nil;
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
            if (!p) { std::fprintf(stderr, "pso %s: %s (skipped)\n", name.c_str(), e.localizedDescription.UTF8String); return p; }
            pso[name] = p;
            return p;
        };

        // ---- synthetic pool: real-weight nibble distribution, scales 116..124 ----
        const size_t poolBytes = size_t(spans) * kSpan;
        id<MTLBuffer> Pool = [dev newBufferWithLength:poolBytes options:MTLResourceStorageModeShared];
        if (!Pool) { std::fprintf(stderr, "pool alloc failed\n"); return 1; }
        {
            static const int kProb[16] = {48, 93, 84, 69, 80, 64, 47, 16, 48, 94, 82, 69, 80, 64, 47, 17};
            int cdf[16], accp = 0;
            for (int i = 0; i < 16; ++i) cdf[i] = (accp += kProb[i]);
            std::vector<uint8_t> pat(1u << 20);
            uint64_t s = 0x9E3779B97F4A7C15ull;
            auto next = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return uint32_t(s >> 11); };
            auto pick = [&](uint32_t r) {
                const int t = int(r % uint32_t(accp));
                for (int i = 0; i < 16; ++i) if (t < cdf[i]) return uint8_t(i);
                return uint8_t(0);
            };
            for (auto& b : pat) b = uint8_t(pick(next()) | (pick(next()) << 4));
            uint8_t* pool = (uint8_t*)Pool.contents;
            for (int sp = 0; sp < spans; ++sp) {
                uint8_t* base = pool + size_t(sp) * kSpan;
                const size_t rot = size_t(next()) % pat.size();   // spans differ
                for (size_t off = 0; off < kSpan; ++off) base[off] = pat[(off + rot) % pat.size()];
                for (uint64_t i = 0; i < 98304; ++i) {
                    base[kW1S + i] = uint8_t(116 + next() % 9);
                    base[kW2S + i] = uint8_t(116 + next() % 9);
                }
            }
        }
        // ---- activations: n tokens of latent (rms ~1), H / Y scratch for up to 4096 calls ----
        const int kMaxCalls = 4096;
        id<MTLBuffer> X = [dev newBufferWithLength:size_t(std::max(n, 64)) * L * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> Hb = [dev newBufferWithLength:size_t(kMaxCalls) * H * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> Yb = [dev newBufferWithLength:size_t(kMaxCalls) * L * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> Yr = [dev newBufferWithLength:size_t(kMaxCalls) * L * 4 options:MTLResourceStorageModeShared];
        {
            std::mt19937 rng(uint32_t(seed) * 7919u + 1u);
            std::normal_distribution<float> nd(0.f, 1.f);
            float* x = (float*)X.contents;
            for (size_t i = 0; i < size_t(std::max(n, 64)) * L; ++i) x[i] = nd(rng);
        }

        // ---- routing ----
        auto route = [&](double alpha, int nl, uint32_t sd, int hot = 0) {   // hot > 0: uniform over hot experts
            std::mt19937 rng(sd);
            std::vector<Op> ops(static_cast<size_t>(nl));
            for (int l = 0; l < nl; ++l) {
                std::vector<int> perm(512);
                for (int e = 0; e < 512; ++e) perm[size_t(e)] = e;
                std::shuffle(perm.begin(), perm.end(), rng);
                std::vector<double> logp(512);
                for (int r = 0; r < 512; ++r)
                    logp[size_t(perm[size_t(r)])] = hot > 0 ? (r < hot ? 0.0 : -1e30) : -alpha * std::log(double(r) + 1.0);
                std::uniform_real_distribution<double> u(1e-12, 1.0);
                std::map<int, std::vector<int>> by_e;   // ascending expert id -> tokens (ascending)
                for (int t = 0; t < n; ++t) {
                    std::vector<std::pair<double, int>> g(512);
                    for (int e = 0; e < 512; ++e) g[size_t(e)] = {logp[size_t(e)] - std::log(-std::log(u(rng))), e};
                    std::partial_sort(g.begin(), g.begin() + 10, g.end(), std::greater<>());
                    for (int k = 0; k < 10; ++k) by_e[g[size_t(k)].second].push_back(t);
                }
                Op& op = ops[size_t(l)];
                int rank = 0;
                for (auto& [e, toks] : by_e) {
                    const uint32_t sp = uint32_t((size_t(l) * 173 + size_t(rank++)) % size_t(spans));
                    for (int t : toks) { op.span.push_back(sp); op.tok.push_back(uint32_t(t)); }
                }
                op.uni = int(by_e.size());
            }
            return ops;
        };
        auto mean_union = [](const std::vector<Op>& ops) {
            double s = 0;
            for (const Op& o : ops) s += o.uni;
            return s / double(ops.size());
        };
        double alpha = 1.0;
        int hot = 0;
        if (hot_fixed > 0) {
            hot = std::max(10, std::min(512, hot_fixed));
        } else if (flat) {   // smallest hot set whose union reaches the target
            for (hot = 10; hot < 512 && mean_union(route(0.0, 4, 99, hot)) < target_union; ++hot) {}
        } else if (alpha_fixed > 0) {
            alpha = alpha_fixed;
        } else {   // fit the Zipf exponent to the target union (bisection on 4 layers)
            double lo = 0.0, hi = 3.0;
            for (int it = 0; it < 18; ++it) {
                const double mid = 0.5 * (lo + hi);
                const double u = mean_union(route(mid, 4, 99));
                if (u > target_union) lo = mid; else hi = mid;
            }
            alpha = 0.5 * (lo + hi);
        }
        const std::vector<Op> ops = route(alpha, layers, uint32_t(seed), hot);
        {
            std::map<int, int> hist;
            int maxg = 0;
            size_t calls = 0;
            for (const Op& o : ops) {
                calls += o.span.size();
                for (size_t i = 0; i < o.span.size();) {
                    size_t j = i;
                    while (j < o.span.size() && o.span[j] == o.span[i]) ++j;
                    const int g = int(j - i);
                    maxg = std::max(maxg, g);
                    hist[g <= 1 ? 1 : g <= 2 ? 2 : g <= 4 ? 4 : g <= 8 ? 8 : g <= 16 ? 16 : g <= 32 ? 32 : 64] += g;
                    i = j;
                }
            }
            if (flat)
                std::printf("routing: n=%d top_k=10 layers=%d flat over %d hot experts -> union %.1f experts/layer, %.1f calls/expert, max group %d\n",
                            n, layers, hot, mean_union(ops), double(calls) / double(layers) / mean_union(ops), maxg);
            else
                std::printf("routing: n=%d top_k=10 layers=%d zipf alpha=%.3f -> union %.1f experts/layer, %.1f calls/expert, max group %d\n",
                            n, layers, alpha, mean_union(ops), double(calls) / double(layers) / mean_union(ops), maxg);
            std::printf("  share of calls by expert group size:");
            for (auto& [g, c] : hist) std::printf("  <=%d: %.1f%%", g, 100.0 * c / double(calls));
            std::printf("\n");
        }

        // ---- encoders ----
        const MTLSize tg128 = MTLSizeMake(128, 1, 1);
        struct Tables { id<MTLBuffer> t1, t2, xy1, xy2; uint32_t nt, nc; };
        // tiles of <= tile calls of one expert; xy: w1 x = token row, y = h row (call); w2 x = h row, y = Y row (call)
        auto tables = [&](const Op& op, uint32_t tile) {
            std::vector<GroupTile> g1, g2;
            const size_t NC = op.span.size();
            std::vector<CallXY> xy1(NC), xy2(NC);
            for (size_t i = 0; i < NC; ++i) {
                xy1[i] = CallXY{uint64_t(op.tok[i]) * L, uint64_t(i) * H};
                xy2[i] = CallXY{uint64_t(i) * H, uint64_t(i) * L};
            }
            for (size_t i = 0; i < NC;) {
                size_t j = i + 1;
                while (j < NC && j - i < tile && op.span[j] == op.span[i]) ++j;
                const uint64_t b = uint64_t(op.span[i]) * kSpan;
                g1.push_back(GroupTile{b + kW1, b + kW1S, uint32_t(i), uint32_t(j - i)});
                g2.push_back(GroupTile{b + kW2, b + kW2S, uint32_t(i), uint32_t(j - i)});
                i = j;
            }
            Tables t;
            t.nt = uint32_t(g1.size());
            t.nc = uint32_t(NC);
            t.t1 = [dev newBufferWithBytes:g1.data() length:g1.size() * sizeof(GroupTile) options:MTLResourceStorageModeShared];
            t.t2 = [dev newBufferWithBytes:g2.data() length:g2.size() * sizeof(GroupTile) options:MTLResourceStorageModeShared];
            t.xy1 = [dev newBufferWithBytes:xy1.data() length:NC * sizeof(CallXY) options:MTLResourceStorageModeShared];
            t.xy2 = [dev newBufferWithBytes:xy2.data() length:NC * sizeof(CallXY) options:MTLResourceStorageModeShared];
            return t;
        };
        auto max_group = [](const Op& op) {
            size_t m = 0, g = 0;
            for (size_t i = 0; i < op.span.size(); ++i) {
                g = i > 0 && op.span[i] == op.span[i - 1] ? g + 1 : 1;
                m = std::max(m, g);
            }
            return m;
        };
        // base: exactly backend_metal.mm experts()' grouped branch
        auto enc_base = [&](id<MTLComputeCommandEncoder> e, const Op& op, const Tables& t, id<MTLBuffer> Y) {
            const size_t mg = max_group(op);
            const char* gk = mg <= 2 ? "mxfp4_matvec_f32_grouped_t2" : mg <= 4 ? "mxfp4_matvec_f32_grouped_t4" : "mxfp4_matvec_f32_grouped";
            const GroupedMatvecParams q1{H, L, t.nt}, q2{L, H, t.nt};
            const ActParams pa{t.nc * H, kClamp};
            [e setComputePipelineState:P(simd, gk)];
            [e setBuffer:Pool offset:0 atIndex:0]; [e setBuffer:X offset:0 atIndex:1]; [e setBuffer:Hb offset:0 atIndex:2];
            [e setBuffer:t.t1 offset:0 atIndex:3]; [e setBuffer:t.xy1 offset:0 atIndex:4]; [e setBytes:&q1 length:sizeof q1 atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(H / 4, t.nt, 1) threadsPerThreadgroup:tg128];
            [e setComputePipelineState:P(glue, "ffn_act")];
            [e setBuffer:Hb offset:0 atIndex:0]; [e setBytes:&pa length:sizeof pa atIndex:1];
            [e dispatchThreadgroups:MTLSizeMake((size_t(t.nc) * H + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [e setComputePipelineState:P(simd, gk)];
            [e setBuffer:Pool offset:0 atIndex:0]; [e setBuffer:Hb offset:0 atIndex:1]; [e setBuffer:Y offset:0 atIndex:2];
            [e setBuffer:t.t2 offset:0 atIndex:3]; [e setBuffer:t.xy2 offset:0 atIndex:4]; [e setBytes:&q2 length:sizeof q2 atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(L / 4, t.nt, 1) threadsPerThreadgroup:tg128];
        };
        auto enc_mma = [&](id<MTLComputeCommandEncoder> e, const std::string& k, uint32_t TN, const Tables& t, id<MTLBuffer> Y,
                           bool fuse) {
            const ExpMmaParams q1{H, L, t.nt, fuse ? 1u : 0u, kClamp}, q2{L, H, t.nt, 0u, kClamp};
            id<MTLComputePipelineState> pk = P(mma, k);
            [e setComputePipelineState:pk];
            [e setBuffer:Pool offset:0 atIndex:0]; [e setBuffer:X offset:0 atIndex:1]; [e setBuffer:Hb offset:0 atIndex:2];
            [e setBuffer:t.t1 offset:0 atIndex:3]; [e setBuffer:t.xy1 offset:0 atIndex:4]; [e setBytes:&q1 length:sizeof q1 atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((H + TN - 1) / TN, t.nt, 1) threadsPerThreadgroup:tg128];
            if (!fuse) {
                const ActParams pa{t.nc * H, kClamp};
                [e setComputePipelineState:P(glue, "ffn_act")];
                [e setBuffer:Hb offset:0 atIndex:0]; [e setBytes:&pa length:sizeof pa atIndex:1];
                [e dispatchThreadgroups:MTLSizeMake((size_t(t.nc) * H + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [e setComputePipelineState:pk];
            }
            [e setBuffer:Pool offset:0 atIndex:0]; [e setBuffer:Hb offset:0 atIndex:1]; [e setBuffer:Y offset:0 atIndex:2];
            [e setBuffer:t.t2 offset:0 atIndex:3]; [e setBuffer:t.xy2 offset:0 atIndex:4]; [e setBytes:&q2 length:sizeof q2 atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((L + TN - 1) / TN, t.nt, 1) threadsPerThreadgroup:tg128];
        };
        // timed pass: every op of `opl` in one command buffer / serial encoder
        auto timed = [&](const std::function<void(id<MTLComputeCommandEncoder>, size_t)>& enc, size_t nops) {
            std::vector<double> ts;
            for (int r = 0; r < reps + 3; ++r) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
                for (size_t i = 0; i < nops; ++i) enc(e, i);
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) { std::fprintf(stderr, "cb failed\n"); std::exit(1); }
                if (r >= 3) ts.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
            }
            return med(ts);
        };
        const double kFlopPerCall = 2.0 * 2.0 * double(H) * double(L);
        auto report = [&](const char* name, double ms, size_t calls, double tiles_w, double uni_bytes) {
            std::printf("  %-26s %8.3f ms/pass  %7.1f us/layer  %6.2f TF/s useful  %5.0f GB/s (union bytes)  %5.0f GB/s (tile bytes)\n", name, ms,
                        1000.0 * ms / double(layers), double(calls) * kFlopPerCall / (ms * 1e-3) / 1e12, uni_bytes / (ms * 1e-3) / 1e9,
                        tiles_w / (ms * 1e-3) / 1e9);
        };

        // ---- realistic prefill chunk ----
        {
            size_t calls = 0;
            double uni = 0;
            for (const Op& o : ops) { calls += o.span.size(); uni += o.uni; }
            const double uni_bytes = uni * double(kSpan);
            std::vector<Tables> tb8, tb16, tb32, tb64;
            for (const Op& o : ops) {
                tb8.push_back(tables(o, 8));
                tb16.push_back(tables(o, 16));
                tb32.push_back(tables(o, 32));
                tb64.push_back(tables(o, 64));
            }
            auto tile_bytes = [&](const std::vector<Tables>& t) {
                double s = 0;
                for (const Tables& x : t) s += double(x.nt) * double(kSpan);
                return s;
            };
            std::printf("== prefill chunk: %d layers, %zu calls, union %.0f experts (%.0f MB of expert weights) ==\n", layers, calls, uni,
                        uni_bytes / 1e6);
            const double b = timed([&](id<MTLComputeCommandEncoder> e, size_t i) { enc_base(e, ops[i], tb8[i], Yr); }, ops.size());
            report("base grouped SIMD (t8)", b, calls, tile_bytes(tb8), uni_bytes);
            struct V { const char* k; uint32_t TM, TN; bool fuse; };
            std::vector<V> vs = {{"mxfp4_mma_t16", 16, 128, true}, {"mxfp4_mma_t16", 16, 128, false}, {"mxfp4_mma_t16_xs", 16, 128, true}};
            if (variants) {
                vs.push_back({"emma_t16_n128_k32_dec0", 16, 128, true});
                vs.push_back({"emma_t8_n128_k32", 8, 128, true});
                vs.push_back({"emma_t16_n32_k32", 16, 32, true});
                for (const char* k : {"emma_t16_n64_k32", "emma_t16_n64_k64"}) vs.push_back({k, 16, 64, true});
                for (const char* k : {"emma_t16_n128_k32_hh", "emma_t16_n128_k32_bb"}) vs.push_back({k, 16, 128, true});
                for (const char* k : {"emma_abl_nomma", "emma_abl_nodec", "emma_abl_nox"}) vs.push_back({k, 16, 128, true});
                vs.push_back({"emma_t32_n64_k32", 32, 64, true});
                vs.push_back({"emma_t32_n128_k32", 32, 128, true});
                vs.push_back({"emma_t64_n64_k32", 64, 64, true});
            }
            for (const V& v : vs) {
                if (!P(mma, v.k)) continue;
                const std::vector<Tables>& t = v.TM == 8 ? tb8 : v.TM == 16 ? tb16 : v.TM == 32 ? tb32 : tb64;
                const double ms = timed([&](id<MTLComputeCommandEncoder> e, size_t i) { enc_mma(e, v.k, v.TN, t[i], Yb, v.fuse); }, ops.size());
                char nm[96];
                std::snprintf(nm, sizeof nm, "%s%s", v.k, v.fuse ? "" : " +act");
                report(nm, ms, calls, tile_bytes(t), uni_bytes);
                std::printf("      speedup vs base x%.2f\n", b / ms);
            }
        }

        // ---- uniform sweep: G experts x t tokens per layer ----
        if (sweep) {
            std::printf("== uniform tiles: per layer G experts x t tokens (calls = G*t), %d layers; us per expert-layer ==\n", layers);
            for (int t : {1, 2, 4, 8, 16, 32, 64}) {
                const int G = std::min(160, std::max(16, 640 / t));
                std::vector<Op> uops(static_cast<size_t>(layers));
                for (int l = 0; l < layers; ++l) {
                    for (int g = 0; g < G; ++g) {
                        const uint32_t sp = uint32_t((size_t(l) * 173 + size_t(g)) % size_t(spans));
                        for (int j = 0; j < t; ++j) {
                            uops[size_t(l)].span.push_back(sp);
                            uops[size_t(l)].tok.push_back(uint32_t((g * 7 + j) % 64));
                        }
                    }
                    uops[size_t(l)].uni = G;
                }
                std::vector<Tables> t8, t16;
                for (const Op& o : uops) { t8.push_back(tables(o, 8)); t16.push_back(tables(o, 16)); }
                const double b = timed([&](id<MTLComputeCommandEncoder> e, size_t i) { enc_base(e, uops[i], t8[i], Yr); }, uops.size());
                const double m = timed([&](id<MTLComputeCommandEncoder> e, size_t i) { enc_mma(e, "mxfp4_mma_t16", 128, t16[i], Yb, true); },
                                       uops.size());
                const double ex = double(G) * layers;
                std::printf("  t=%2d G=%3d: base %7.2f us/expert (%4.0f GB/s, %5.2f TF)  mma %7.2f us/expert (%4.0f GB/s, %5.2f TF)  x%.2f\n", t, G,
                            1000 * b / ex, ex * kSpan / (b * 1e-3) / 1e9, ex * t * kFlopPerCall / (b * 1e-3) / 1e12, 1000 * m / ex,
                            ex * kSpan / (m * 1e-3) / 1e9, ex * t * kFlopPerCall / (m * 1e-3) / 1e12, b / m);
            }
        }

        // ---- numerics + independence ----
        if (check) {
            const Op& op = ops[0];
            const Tables t8 = tables(op, 8), t16 = tables(op, 16);
            auto run1 = [&](const std::function<void(id<MTLComputeCommandEncoder>)>& enc) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
                enc(e);
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            };
            const size_t NC = op.span.size();
            run1([&](id<MTLComputeCommandEncoder> e) { enc_base(e, op, t8, Yr); });
            std::vector<float> yb((float*)Yr.contents, (float*)Yr.contents + NC * L);
            std::vector<float> hb((float*)Hb.contents, (float*)Hb.contents + NC * H);
            auto get_mma = [&](const char* k, bool fuse) {
                run1([&](id<MTLComputeCommandEncoder> e) { enc_mma(e, k, 128, t16, Yb, fuse); });
                return std::vector<float>((float*)Yb.contents, (float*)Yb.contents + NC * L);
            };
            const std::vector<float> ym = get_mma("mxfp4_mma_t16", true);
            const std::vector<float> ymu = get_mma("mxfp4_mma_t16", false);
            const std::vector<float> yx = get_mma("mxfp4_mma_t16_xs", true);
            // exact double reference for a subset of calls
            const uint8_t* pool = (const uint8_t*)Pool.contents;
            const float* x = (const float*)X.contents;
            std::vector<size_t> sub;
            for (size_t c = 0; c < NC; c += std::max<size_t>(1, NC / 24)) sub.push_back(c);
            struct E { double se = 0, sr = 0, mx = 0, mref = 0; };
            E eb, em, emu, ex_, ebm;
            for (size_t c : sub) {
                const uint8_t* sp = pool + size_t(op.span[c]) * kSpan;
                std::vector<double> h(H), y(L);
                for (uint32_t r = 0; r < H; ++r) {
                    double a = 0;
                    for (uint32_t k = 0; k < L; ++k) a += wval(sp, kW1, kW1S, L, r, k) * double(x[size_t(op.tok[c]) * L + k]);
                    h[r] = act_d(a);
                }
                for (uint32_t r = 0; r < L; ++r) {
                    double a = 0;
                    for (uint32_t k = 0; k < H; ++k) a += wval(sp, kW2, kW2S, H, r, k) * h[k];
                    y[r] = a;
                }
                auto acc = [&](E& e, const std::vector<float>& v) {
                    for (uint32_t r = 0; r < L; ++r) {
                        const double d = double(v[c * L + r]) - y[r];
                        e.se += d * d;
                        e.sr += y[r] * y[r];
                        e.mx = std::max(e.mx, std::fabs(d));
                        e.mref = std::max(e.mref, std::fabs(y[r]));
                    }
                };
                acc(eb, yb);
                acc(em, ym);
                acc(emu, ymu);
                acc(ex_, yx);
            }
            for (size_t c = 0; c < NC; ++c)
                for (uint32_t r = 0; r < L; ++r) {
                    const double d = double(ym[c * L + r]) - double(yb[c * L + r]);
                    ebm.se += d * d;
                    ebm.sr += double(yb[c * L + r]) * double(yb[c * L + r]);
                    ebm.mx = std::max(ebm.mx, std::fabs(d));
                    ebm.mref = std::max(ebm.mref, std::fabs(double(yb[c * L + r])));
                }
            auto pr = [](const char* nm, const E& e) {
                std::printf("  %-34s rel-L2 %.3e  max|d| %.3e  (max|ref| %.3e, max|d|/max|ref| %.2e)\n", nm, std::sqrt(e.se / e.sr), e.mx,
                            e.mref, e.mx / e.mref);
            };
            std::printf("== numerics, layer 0 (%zu calls; exact = double math on the same MXFP4 weights) ==\n", NC);
            pr("base SIMD f32 vs exact", eb);
            pr("mma fp16-x (fused act) vs exact", em);
            pr("mma fp16-x (separate act) vs exact", emu);
            pr("mma hi+lo x vs exact", ex_);
            pr("mma fp16-x vs base (all calls)", ebm);
            std::printf("  fused act == separate ffn_act: %s\n",
                        std::memcmp(ym.data(), ymu.data(), ym.size() * 4) == 0 ? "bitwise" : "NOT bitwise");
            // independence: every call alone in its own tile (n = 1), and the calls in reversed tile order
            {
                std::vector<GroupTile> g1, g2;
                for (size_t i = 0; i < NC; ++i) {
                    const uint64_t b = uint64_t(op.span[i]) * kSpan;
                    g1.push_back(GroupTile{b + kW1, b + kW1S, uint32_t(i), 1u});
                    g2.push_back(GroupTile{b + kW2, b + kW2S, uint32_t(i), 1u});
                }
                Tables s = t16;
                s.nt = uint32_t(g1.size());
                s.t1 = [dev newBufferWithBytes:g1.data() length:g1.size() * sizeof(GroupTile) options:MTLResourceStorageModeShared];
                s.t2 = [dev newBufferWithBytes:g2.data() length:g2.size() * sizeof(GroupTile) options:MTLResourceStorageModeShared];
                run1([&](id<MTLComputeCommandEncoder> e) { enc_mma(e, "mxfp4_mma_t16", 128, s, Yb, true); });
                const bool alone = std::memcmp(Yb.contents, ym.data(), ym.size() * 4) == 0;
                // a permuted call layout: within each expert, reverse the call order (different tile slots / mates)
                std::vector<uint32_t> perm(NC);
                for (size_t i = 0; i < NC;) {
                    size_t j = i;
                    while (j < NC && op.span[j] == op.span[i]) ++j;
                    for (size_t k = i; k < j; ++k) perm[k] = uint32_t(i + (j - 1 - k));
                    i = j;
                }
                Op rop = op;
                for (size_t i = 0; i < NC; ++i) rop.tok[i] = op.tok[perm[i]];
                const Tables rt = tables(rop, 16);
                run1([&](id<MTLComputeCommandEncoder> e) { enc_mma(e, "mxfp4_mma_t16", 128, rt, Yb, true); });
                bool rev = true;
                for (size_t i = 0; i < NC; ++i)
                    rev = rev && std::memcmp((float*)Yb.contents + i * L, ym.data() + size_t(perm[i]) * L, L * 4) == 0;
                run1([&](id<MTLComputeCommandEncoder> e) { enc_mma(e, "mxfp4_mma_t16", 128, t16, Yb, true); });
                const bool rep = std::memcmp(Yb.contents, ym.data(), ym.size() * 4) == 0;
                std::printf("  independence: each call alone in a 1-call tile == chunk tiles: %s; reversed tile order: %s; repeat: %s\n",
                            alone ? "bitwise" : "NOT bitwise", rev ? "bitwise" : "NOT bitwise", rep ? "bitwise" : "NOT bitwise");
            }
            (void)hb;
        }
        std::printf("done\n");
    }
    return 0;
}
