// Experts engine-vs-probe gap probe (experts-gap round).
// The engine runs each decode MoE layer's experts op (batched w1 -> ffn_act -> batched w2, 10
// calls, shared x) ALONE in its own command buffer, between other work (mixer, dense FFN,
// router, combine). mxfp4_probe measured 28 layers back-to-back in one encoder. This probe
// measures the SAME dispatches (same kernels, grids, call tables) in engine-like contexts and
// reports the experts command buffer's GPU duration (GPUEndTime - GPUStartTime) per context.
//
//   clang++ -std=c++17 -O2 -fobjc-arc tools/expgap_probe.mm -framework Foundation -framework Metal -o build/expgap_probe
//   build/expgap_probe [repo root] [--filler-mb N] [--spin-us N] [--reps N] [--nocopy]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

struct ActParams { uint32_t n; float c; };
struct BatchedMatvecParams { uint32_t N, K, n_calls; };
struct MatvecCall { uint64_t w, s, x, y; };
struct FillParams { uint32_t n4; uint32_t iters; };
struct TouchParams { uint32_t n4, stride4, passes; };

static constexpr uint64_t kSpan = 3342336;
static constexpr uint64_t kW1 = 0, kW1S = 1572864, kW2 = 1671168, kW2S = 3244032;
static constexpr int kSpans = 280, kLayers = 28, kTopK = 10;
static constexpr uint32_t kH = 4096, kL = 768;

static const char* kAuxSrc = R"METAL(
#include <metal_stdlib>
using namespace metal;
struct ActParams { uint n; float c; };
struct FillParams { uint n4; uint iters; };
struct TouchParams { uint n4; uint stride4; uint passes; };
// passes x n4 uint4 (SLC-resident when n4 is small), grid-stride
kernel void fill_repeat(device const uint4* B [[buffer(0)]], device uint* O [[buffer(1)]], constant TouchParams& p [[buffer(2)]],
                        uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    uint a = 0;
    for (uint r = 0; r < p.passes; ++r)
        for (uint i = gid; i < p.n4; i += gsz) { const uint4 v = B[i]; a ^= v.x ^ v.y ^ v.z ^ v.w ^ r; }
    if (a == 0x12345678u) O[gid & 1023u] = a;
}
// one uint4 per stride4 (e.g. one per 16 KB page): many translations, little traffic
kernel void fill_touch(device const uint4* B [[buffer(0)]], device uint* O [[buffer(1)]], constant TouchParams& p [[buffer(2)]],
                       uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    uint a = 0;
    const uint n = p.n4 / p.stride4;
    for (uint r = 0; r < p.passes; ++r)
        for (uint i = gid; i < n; i += gsz) { const uint4 v = B[i * p.stride4 + (r & 7u)]; a ^= v.x ^ v.w; }
    if (a == 0x12345678u) O[gid & 1023u] = a;
}
// engine-like data dependency: reads Y (all calls), writes X (next layer's input)
kernel void dep_combine(device const float* Y [[buffer(0)]], device float* X [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i >= 768u) return;
    float a = 0.0f;
    for (uint c = 0; c < 10u; ++c) a += Y[c * 768u + i];
    if (a == 1234567.0f) X[i] = a;   // never: X keeps its values, but the hazard is real
}
// load-only twin of mxfp4_matvec_f32_batched (same grid, 2 rows per simdgroup, the same weight
// words and scale bytes per lane, same call table): the memory-side floor in any context
struct BatchedMatvecParams { uint N; uint K; uint n_calls; };
struct MatvecCall { ulong w; ulong s; ulong x; ulong y; };
kernel void load_batched(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],
                         device float* Y [[buffer(2)]], device const MatvecCall* calls [[buffer(3)]],
                         constant BatchedMatvecParams& p [[buffer(4)]],
                         uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
                         uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tgid.x * nsg + sgid) * 2u;
    if (r0 >= p.N || tgid.y >= p.n_calls) return;
    const MatvecCall c = calls[tgid.y];
    const uint wpr = p.K / 8u, bpr = p.K / 32u;
    uint a = 0;
    for (uint r = 0; r < 2u; ++r) {
        device const uint* wrow = reinterpret_cast<device const uint*>(W + c.w) + ulong(r0 + r) * wpr;
        device const uchar* srow = W + c.s + ulong(r0 + r) * bpr;
        for (uint wi = lane; wi < wpr; wi += 32u) a ^= wrow[wi] ^ uint(srow[wi >> 2]);
    }
    a = simd_sum(a);
    if (lane == 0) Y[c.y + r0] = float(a) + X[c.x];
}
// one load per 16 KB page of a layer's 10 expert spans (translation warm-up)
kernel void span_touch(device const uint* P [[buffer(0)]], device uint* O [[buffer(1)]], constant ulong& base [[buffer(2)]],
                       uint gid [[thread_position_in_grid]]) {
    const ulong span = 3342336ul, pages = (span * 10ul) / 16384ul;
    if (gid >= pages) return;
    const uint v = P[(base + ulong(gid) * 16384ul) / 4ul];
    if (v == 0x9E3779B9u) O[gid & 1023u] = v;
}
kernel void ffn_act(device float* h [[buffer(0)]], constant ActParams& p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const float x = h[i];
    const float y = p.c > 0.0f ? p.c * tanh(x / p.c) : x;
    const float r = max(y, 0.0f);
    h[i] = r * r;
}
// streams n4 uint4 (dense-weight-like traffic), grid-stride
kernel void fill_stream(device const uint4* B [[buffer(0)]], device uint* O [[buffer(1)]], constant FillParams& p [[buffer(2)]],
                        uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    uint a = 0;
    for (uint i = gid; i < p.n4; i += gsz) { const uint4 v = B[i]; a ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (a == 0x12345678u) O[gid & 1023u] = a;
}
// ALU only (no memory traffic)
kernel void fill_spin(device uint* O [[buffer(0)]], constant FillParams& p [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    float a = float(gid) * 1e-7f, b = 1.0001f;
    for (uint i = 0; i < p.iters; ++i) { a = fma(a, b, 1e-9f); b = fma(b, 0.99999f, 1e-6f); }
    if (a == 12345.0f) O[gid & 1023u] = as_type<uint>(a);
}
)METAL";

static double med(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string root = ".", kfile;
        int fillerMB = 256, spinIters = 2000, reps = 9;
        bool nocopy = false, split = false, loadOnly = false, quick = false;
        int nPools = 1;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--filler-mb" && i + 1 < argc) fillerMB = atoi(argv[++i]);
            else if (a == "--spin" && i + 1 < argc) spinIters = atoi(argv[++i]);
            else if (a == "--reps" && i + 1 < argc) reps = atoi(argv[++i]);
            else if (a == "--nocopy") nocopy = true;
            else if (a == "--split") split = true;
            else if (a == "--loadonly") loadOnly = true;
            else if (a == "--quick") quick = true;
            else if (a == "--kfile" && i + 1 < argc) kfile = argv[++i];
            else if (a == "--pools" && i + 1 < argc) nPools = std::max(1, atoi(argv[++i]));
            else root = a;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:@((kfile.empty() ? root + "/kernels/mxfp4/mxfp4_kernels.metal" : kfile).c_str())
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) { std::fprintf(stderr, "cannot read kernels\n"); return 1; }
        id<MTLLibrary> klib = [dev newLibraryWithSource:src options:opts error:&err];
        id<MTLLibrary> alib = [dev newLibraryWithSource:@(kAuxSrc) options:opts error:&err];
        if (!klib || !alib) { std::fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String); return 1; }
        auto pso = [&](id<MTLLibrary> lib, const char* n) {
            NSError* e = nil;
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(n)] error:&e];
            if (!p) { std::fprintf(stderr, "pso %s\n", n); std::exit(1); }
            return p;
        };
        id<MTLComputePipelineState> Pb = pso(klib, "mxfp4_matvec_f32_batched"), Pa = pso(alib, "ffn_act"),
                                    Pfs = pso(alib, "fill_stream"), Pfp = pso(alib, "fill_spin");

        id<MTLComputePipelineState> Pfr = pso(alib, "fill_repeat"), Pft = pso(alib, "fill_touch"), Pdep = pso(alib, "dep_combine"), Ptouch = pso(alib, "span_touch"), Plo = pso(alib, "load_batched");
        (void)Pfs;
        // ---- pools (same synthetic bytes as mxfp4_probe); --pools N rotates N copies per pass ----
        const size_t poolBytes = size_t(kSpans) * kSpan;
        std::vector<id<MTLBuffer>> pools;
        for (int pi = 0; pi < nPools; ++pi) {
            id<MTLBuffer> Pool;
            if (nocopy) {
                void* m = mmap(nullptr, (poolBytes + 16383) / 16384 * 16384, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
                Pool = [dev newBufferWithBytesNoCopy:m length:(poolBytes + 16383) / 16384 * 16384 options:MTLResourceStorageModeShared deallocator:nil];
            } else {
                Pool = [dev newBufferWithLength:poolBytes options:MTLResourceStorageModeShared];
            }
            static const int kProb[16] = {48, 93, 84, 69, 80, 64, 47, 16, 48, 94, 82, 69, 80, 64, 47, 17};
            int cdf[16], acc = 0;
            for (int i = 0; i < 16; ++i) cdf[i] = (acc += kProb[i]);
            static uint8_t pat[1u << 20];
            uint64_t s = 0x9E3779B97F4A7C15ull + uint64_t(pi);
            auto next = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return uint32_t(s); };
            auto pick = [&](uint32_t r) { const int t = int(r % uint32_t(acc)); for (int i = 0; i < 16; ++i) if (t < cdf[i]) return uint8_t(i); return uint8_t(0); };
            for (size_t i = 0; i < sizeof pat; ++i) pat[i] = uint8_t(pick(next()) | (pick(next()) << 4));
            uint8_t* pool = (uint8_t*)Pool.contents;
            for (int sp = 0; sp < kSpans; ++sp) {
                uint8_t* base = pool + size_t(sp) * kSpan;
                for (size_t off = 0; off < kSpan; off += sizeof pat) std::memcpy(base + off, pat, std::min(sizeof pat, size_t(kSpan) - off));
                for (uint64_t i = 0; i < 98304; ++i) {
                    base[kW1S + i] = uint8_t(120 + ((i * 7 + sp * 3) % 2));
                    base[kW2S + i] = uint8_t(120 + ((i * 5 + sp) % 2));
                }
            }
            pools.push_back(Pool);
        }
        int passNo = 0;
        id<MTLBuffer> Pool = pools[0];
        auto nextPool = [&] { Pool = pools[size_t(passNo++ % nPools)]; };
        id<MTLBuffer> X = [dev newBufferWithLength:kL * 4 * 16 options:MTLResourceStorageModeShared];
        {
            float* x = (float*)X.contents;
            uint64_t s = 0x123456789ABCDEFull;
            for (size_t i = 0; i < kL * 16; ++i) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; x[i] = float(int32_t(s >> 16) - 32768) / 32768.f; }
        }
        id<MTLBuffer> Hb = [dev newBufferWithLength:kTopK * kH * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> Y = [dev newBufferWithLength:kTopK * kL * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> Fill = [dev newBufferWithLength:size_t(std::max(1, fillerMB)) << 20 options:MTLResourceStorageModeShared];
        std::memset(Fill.contents, 0x5A, Fill.length);
        std::vector<id<MTLBuffer>> c1(kLayers), c2(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            MatvecCall ca[kTopK], cb2[kTopK];
            for (int e = 0; e < kTopK; ++e) {
                const uint64_t sp = uint64_t(l * kTopK + e) * kSpan;
                ca[e] = MatvecCall{sp + kW1, sp + kW1S, 0, uint64_t(e) * kH};   // shared x (decode n = 1)
                cb2[e] = MatvecCall{sp + kW2, sp + kW2S, uint64_t(e) * kH, uint64_t(e) * kL};
            }
            c1[l] = [dev newBufferWithBytes:ca length:sizeof ca options:MTLResourceStorageModeShared];
            c2[l] = [dev newBufferWithBytes:cb2 length:sizeof cb2 options:MTLResourceStorageModeShared];
        }
        const BatchedMatvecParams p1{kH, kL, kTopK}, p2{kL, kH, kTopK};
        const ActParams pa{kTopK * kH, 16.f};
        const MTLSize tg = MTLSizeMake(128, 1, 1);
        auto encW1 = [&](id<MTLComputeCommandEncoder> e, int l) {
            [e setComputePipelineState:loadOnly ? Plo : Pb];
            [e setBuffer:Pool offset:0 atIndex:0];
            [e setBuffer:X offset:0 atIndex:1];
            [e setBuffer:Hb offset:0 atIndex:2];
            [e setBuffer:c1[l] offset:0 atIndex:3];
            [e setBytes:&p1 length:sizeof p1 atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(kH / 8, kTopK, 1) threadsPerThreadgroup:tg];
        };
        auto encW2 = [&](id<MTLComputeCommandEncoder> e, int l) {
            [e setComputePipelineState:Pa];
            [e setBuffer:Hb offset:0 atIndex:0];
            [e setBytes:&pa length:sizeof pa atIndex:1];
            [e dispatchThreadgroups:MTLSizeMake((kTopK * kH + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [e setComputePipelineState:loadOnly ? Plo : Pb];
            [e setBuffer:Pool offset:0 atIndex:0];
            [e setBuffer:Hb offset:0 atIndex:1];
            [e setBuffer:Y offset:0 atIndex:2];
            [e setBuffer:c2[l] offset:0 atIndex:3];
            [e setBytes:&p2 length:sizeof p2 atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(kL / 8, kTopK, 1) threadsPerThreadgroup:tg];
        };
        auto experts = [&](id<MTLComputeCommandEncoder> e, int l) { encW1(e, l); encW2(e, l); };
        auto dep = [&](id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:Pdep];
            [e setBuffer:Y offset:0 atIndex:0];
            [e setBuffer:X offset:0 atIndex:1];
            [e dispatchThreadgroups:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };
        // fillers bind Hb as their (never written) output: like the engine's workspace buffer,
        // the experts cb then depends on the filler cb (no cross-cb overlap).
        auto fillRepeat = [&](id<MTLComputeCommandEncoder> e, size_t bytes, uint32_t passes) {
            const TouchParams t{uint32_t(bytes / 16), 1u, passes};
            [e setComputePipelineState:Pfr];
            [e setBuffer:Fill offset:0 atIndex:0];
            [e setBuffer:Hb offset:0 atIndex:1];
            [e setBytes:&t length:sizeof t atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(40 * 24, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };
        auto fillTouch = [&](id<MTLComputeCommandEncoder> e, size_t bytes, uint32_t strideBytes, uint32_t passes) {
            const TouchParams t{uint32_t(bytes / 16), strideBytes / 16u, passes};
            [e setComputePipelineState:Pft];
            [e setBuffer:Fill offset:0 atIndex:0];
            [e setBuffer:Hb offset:0 atIndex:1];
            [e setBytes:&t length:sizeof t atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(40 * 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };
        const FillParams fpp{0, uint32_t(spinIters)};
        auto fillSpin = [&](id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:Pfp];
            [e setBuffer:Hb offset:0 atIndex:0];
            [e setBytes:&fpp length:sizeof fpp atIndex:1];
            [e dispatchThreadgroups:MTLSizeMake(40 * 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };
        auto spanTouch = [&](id<MTLComputeCommandEncoder> e, int l) {
            const uint64_t base = uint64_t(l) * kTopK * kSpan;
            [e setComputePipelineState:Ptouch];
            [e setBuffer:Pool offset:0 atIndex:0];
            [e setBuffer:Hb offset:0 atIndex:1];
            [e setBytes:&base length:sizeof base atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake((kTopK * kSpan / 16384 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };
        using Enc = std::function<void(id<MTLComputeCommandEncoder>)>;
        auto cbOf = [&](const Enc& f) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            f(e);
            [e endEncoding];
            [cb commit];
            return cb;
        };
        auto dur = [](id<MTLCommandBuffer> cb) { return (cb.GPUEndTime - cb.GPUStartTime) * 1e6; };

        std::printf("== expgap probe: 28 layers x 10 experts (batched w1 -> ffn_act -> w2, shared x), %s pool x%d, %d reps interleaved%s\n",
                    nocopy ? "no-copy mmap" : "device", nPools, reps, split ? ", w1 | act+w2 split cbs" : "");
        if (!kfile.empty()) std::printf("   (kernels: %s)\n", kfile.c_str());
        if (loadOnly) std::printf("   (LOAD-ONLY twin kernels instead of the MXFP4 matvecs: memory-side floor)\n");
        for (int r = 0; r < 3; ++r) {
            nextPool();
            [cbOf([&](id<MTLComputeCommandEncoder> e) { for (int l = 0; l < kLayers; ++l) experts(e, l); }) waitUntilCompleted];
        }
        if (!kfile.empty()) {   // bitwise: variant vs the repo kernel on the same inputs (w1 and w2, 28 layers)
            NSString* rs = [NSString stringWithContentsOfFile:@((root + "/kernels/mxfp4/mxfp4_kernels.metal").c_str())
                                                     encoding:NSUTF8StringEncoding error:&err];
            id<MTLLibrary> rlib = [dev newLibraryWithSource:rs options:opts error:&err];
            id<MTLComputePipelineState> Pref = pso(rlib, "mxfp4_matvec_f32_batched");
            id<MTLBuffer> h2 = [dev newBufferWithLength:Hb.length options:MTLResourceStorageModeShared];
            id<MTLBuffer> y2 = [dev newBufferWithLength:Y.length options:MTLResourceStorageModeShared];
            bool same = true;
            Pool = pools[0];
            for (int l = 0; l < kLayers; ++l) {
                for (int v = 0; v < 2; ++v) {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:v ? Pref : Pb];
                    [e setBuffer:Pool offset:0 atIndex:0];
                    [e setBuffer:X offset:0 atIndex:1];
                    [e setBuffer:(v ? h2 : Hb) offset:0 atIndex:2];
                    [e setBuffer:c1[l] offset:0 atIndex:3];
                    [e setBytes:&p1 length:sizeof p1 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(kH / 8, kTopK, 1) threadsPerThreadgroup:tg];
                    [e setBuffer:(v ? h2 : Hb) offset:0 atIndex:1];
                    [e setBuffer:(v ? y2 : Y) offset:0 atIndex:2];
                    [e setBuffer:c2[l] offset:0 atIndex:3];
                    [e setBytes:&p2 length:sizeof p2 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(kL / 8, kTopK, 1) threadsPerThreadgroup:tg];
                    [e endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
                same = same && std::memcmp(Hb.contents, h2.contents, Hb.length) == 0 && std::memcmp(Y.contents, y2.contents, Y.length) == 0;
            }
            std::printf("   bitwise variant == repo kernel (w1 h + w2 y, 28 layers): %s\n", same ? "YES" : "NO");
        }
        const size_t MB = size_t(1) << 20, FB = Fill.length;
        struct Ctx { std::string name; std::function<void(id<MTLComputeCommandEncoder>, int)> pre; };
        std::vector<Ctx> ctx;
        ctx.push_back({"none (1 layer per cb, back-to-back)", nullptr});
        if (quick) {
            ctx.push_back({"stream 128 MB", [&](id<MTLComputeCommandEncoder> e, int) { fillRepeat(e, 128 * MB, 1); }});
            ctx.push_back({"stream 256 MB", [&](id<MTLComputeCommandEncoder> e, int) { fillRepeat(e, FB, 1); }});
        } else {
        ctx.push_back({"ALU spin", [&](id<MTLComputeCommandEncoder> e, int) { fillSpin(e); }});
        for (size_t mb : {8, 32, 64, 128, 256})
            if (mb * MB <= FB) ctx.push_back({"stream " + std::to_string(mb) + " MB", [&, mb](id<MTLComputeCommandEncoder> e, int) { fillRepeat(e, mb * MB, 1); }});
        ctx.push_back({"stream 4 MB x64 (SLC-resident, 256 MB traffic)", [&](id<MTLComputeCommandEncoder> e, int) { fillRepeat(e, 4 * MB, 64); }});
        ctx.push_back({"page-touch 16 B / 16 KB over 256 MB x4", [&](id<MTLComputeCommandEncoder> e, int) { fillTouch(e, FB, 16384, 4); }});
        ctx.push_back({"line-touch 16 B / 128 B over 256 MB", [&](id<MTLComputeCommandEncoder> e, int) { fillTouch(e, FB, 128, 1); }});
        ctx.push_back({"stream 128 MB + touch layer pages", [&](id<MTLComputeCommandEncoder> e, int l) { fillRepeat(e, 128 * MB, 1); spanTouch(e, l); }});
        ctx.push_back({"stream 256 MB + touch layer pages", [&](id<MTLComputeCommandEncoder> e, int l) { fillRepeat(e, FB, 1); spanTouch(e, l); }});
        }
        const size_t NC = ctx.size();
        std::vector<std::vector<double>> d(NC), d1(NC), d2(NC), pre(NC);
        std::vector<double> m0, mEnc, mDep, mDepCb, mDepCb2;
        for (int r = 0; r < reps; ++r) {
            nextPool();
            id<MTLCommandBuffer> one = cbOf([&](id<MTLComputeCommandEncoder> e) { for (int l = 0; l < kLayers; ++l) experts(e, l); });
            [one waitUntilCompleted];
            m0.push_back(dur(one) / kLayers);
            nextPool();
            {   // one cb, one encoder per layer
                id<MTLCommandBuffer> cb = [q commandBuffer];
                for (int l = 0; l < kLayers; ++l) {
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    experts(e, l);
                    [e endEncoding];
                }
                [cb commit];
                [cb waitUntilCompleted];
                mEnc.push_back(dur(cb) / kLayers);
            }
            nextPool();
            {   // one cb, one encoder, dependent combine between layers
                id<MTLCommandBuffer> cb = cbOf([&](id<MTLComputeCommandEncoder> e) { for (int l = 0; l < kLayers; ++l) { experts(e, l); dep(e); } });
                [cb waitUntilCompleted];
                mDep.push_back(dur(cb) / kLayers);
            }
            nextPool();
            {   // 28 cbs [experts + dep]   and   14 cbs [experts+dep x2]
                std::vector<id<MTLCommandBuffer>> v;
                for (int l = 0; l < kLayers; ++l) v.push_back(cbOf([&](id<MTLComputeCommandEncoder> e) { experts(e, l); dep(e); }));
                [v.back() waitUntilCompleted];
                mDepCb.push_back((v.back().GPUEndTime - v.front().GPUStartTime) * 1e6 / kLayers);
                nextPool();
                v.clear();
                for (int l = 0; l < kLayers; l += 2)
                    v.push_back(cbOf([&](id<MTLComputeCommandEncoder> e) { experts(e, l); dep(e); experts(e, l + 1); dep(e); }));
                [v.back() waitUntilCompleted];
                mDepCb2.push_back((v.back().GPUEndTime - v.front().GPUStartTime) * 1e6 / kLayers);
            }
            for (size_t c = 0; c < NC; ++c) {
                nextPool();
                std::vector<id<MTLCommandBuffer>> pc, e1, e2;
                for (int l = 0; l < kLayers; ++l) {
                    if (ctx[c].pre) pc.push_back(cbOf([&](id<MTLComputeCommandEncoder> e) { ctx[c].pre(e, l); }));
                    if (split) {
                        e1.push_back(cbOf([&](id<MTLComputeCommandEncoder> e) { encW1(e, l); }));
                        e2.push_back(cbOf([&](id<MTLComputeCommandEncoder> e) { encW2(e, l); }));
                    } else {
                        e1.push_back(cbOf([&](id<MTLComputeCommandEncoder> e) { experts(e, l); }));
                    }
                }
                [(split ? e2.back() : e1.back()) waitUntilCompleted];
                for (int l = 0; l < kLayers; ++l) {
                    const size_t i = size_t(l);
                    if (split) {
                        d1[c].push_back(dur(e1[i]));
                        d2[c].push_back(dur(e2[i]));
                        d[c].push_back((e2[i].GPUEndTime - e1[i].GPUStartTime) * 1e6);
                    } else {
                        d[c].push_back(dur(e1[i]));
                    }
                    if (!pc.empty()) pre[c].push_back(dur(pc[i]));
                }
            }
        }
        std::printf("  %-50s: %6.2f us/layer\n", "ref: one cb, 28 layers in one encoder", med(m0));
        std::printf("  %-50s: %6.2f us/layer\n", "ref: one cb, one encoder per layer", med(mEnc));
        std::printf("  %-50s: %6.2f us/layer\n", "ref: one cb/encoder, dependent combine per layer", med(mDep));
        std::printf("  %-50s: %6.2f us/layer (wall first start..last end)\n", "ref: 28 cbs [experts+combine]", med(mDepCb));
        std::printf("  %-50s: %6.2f us/layer (wall first start..last end)\n", "ref: 14 cbs [2 x (experts+combine)]", med(mDepCb2));
        for (size_t c = 0; c < NC; ++c) {
            std::printf("  ctx %-46s: %6.2f us/layer", ctx[c].name.c_str(), med(d[c]));
            if (split) std::printf("  [w1 %.2f | act+w2 %.2f]", med(d1[c]), med(d2[c]));
            if (!pre[c].empty()) std::printf("  (filler %.1f us)", med(pre[c]));
            std::printf("\n");
        }
        std::printf("done\n");
    }
    return 0;
}
