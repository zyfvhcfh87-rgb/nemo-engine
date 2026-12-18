// MXFP4 expert-matvec bandwidth probe (experts-kernel round).
// Synthetic expert pool (280 spans = 28 MoE layers x 10 experts, 936 MB > SLC), streamed
// once per pass like a decode step. No model, no real weights.
//
//   clang++ -std=c++17 -O2 -fobjc-arc tools/mxfp4_probe.mm -framework Foundation -framework Metal -o build/mxfp4_probe
//   build/mxfp4_probe [repo root] [--dump DIR] [--nsg N] [--kernels FILE]
//
// Measures, for w1 [4096,768] and w2 [768,4096] (fp4 weights + ue8m0 scales):
//   batched (mxfp4_matvec_f32_batched, decode path: 10 calls/layer, 28 layers/pass)
//   grouped t2 / t4 / t8 / t1 (mxfp4_matvec_f32_grouped[_t2/_t4], 10 tiles x TILE calls/layer)
//   load-only ceilings: pool-flat 16 B/lane (unroll 4), row-mapped 16 B/lane, row-mapped 4 B/lane
// Checks grouped variants == batched bitwise on shared call lists, and dumps every kernel's
// output under --dump DIR for a before/after bitwise comparison.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sys/mman.h>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

struct MatvecParams { uint32_t N, K; };
struct PoolParams { uint32_t vecs, vecPer, span, wOff, sOff, nThreads; };
struct ActParams { uint32_t n; float c; };
struct BatchedMatvecParams { uint32_t N, K, n_calls; };
struct MatvecCall { uint64_t w, s, x, y; };
struct GroupedMatvecParams { uint32_t N, K, n_tiles; };
struct GroupTile { uint64_t w, s; uint32_t c0, n; };
struct CallXY { uint64_t x, y; };

static constexpr uint64_t kSpan = 3342336;
static constexpr uint64_t kW1 = 0, kW1S = 1572864, kW2 = 1671168, kW2S = 3244032;
static constexpr int kSpans = 280;

static const char* kLoadOnlySrc = R"METAL(
#include <metal_stdlib>
using namespace metal;
struct PoolParams { uint vecs; uint vecPer; uint span; uint wOff; uint sOff; uint nThreads; };
struct MatvecParams { uint N; uint K; };
// flat over one layer's 10 experts (pool bound at the layer's first span): U=4 vectors/thread
kernel void load_pool16(device const uchar* Pool [[buffer(0)]], device float* O [[buffer(1)]],
                        constant PoolParams& p [[buffer(2)]],
                        uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint tgsize = p.nThreads;
    uint a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    const uint nthreads = p.vecs / 4u;   // 4 vectors per thread
    for (uint i = gid; i < nthreads; i += tgsize) {
        for (uint u = 0; u < 4u; ++u) {
            const uint vi = i * 4u + u;
            const uint ex = vi / p.vecPer, lv = vi - ex * p.vecPer;
            device const uchar* base = Pool + ex * p.span;
            const uint4 v = reinterpret_cast<device const uint4*>(base + p.wOff)[lv];
            const uint s = uint(base[p.sOff + lv]);
            const uint x = v.x ^ v.y ^ v.z ^ v.w ^ s;
            if (u == 0) a0 ^= x; else if (u == 1) a1 ^= x; else if (u == 2) a2 ^= x; else a3 ^= x;
        }
    }
    uint acc = a0 ^ a1 ^ a2 ^ a3;
    acc = simd_sum(acc);
    if (lane == 0) O[(gid / 32u) & 0xFFFFu] = float(acc);
}
// row-mapped 16 B/lane, same grid as the batched matvec (grid.y = 10 experts)
kernel void load_row16(device const uchar* Pool [[buffer(0)]], device float* O [[buffer(1)]],
                       constant MatvecParams& p [[buffer(2)]], constant PoolParams& pp [[buffer(3)]],
                       uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
                       uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tgid.x * nsg + sgid;
    if (row >= p.N || tgid.y >= 10u) return;
    const uint vecs = p.K / 32u;
    device const uchar* base = Pool + tgid.y * pp.span;
    device const uint4* wrow = reinterpret_cast<device const uint4*>(base + pp.wOff) + ulong(row) * vecs;
    device const uchar* srow = base + pp.sOff + ulong(row) * vecs;
    uint acc = 0;
    for (uint b = lane; b < vecs; b += 32u) {
        const uint4 v = wrow[b];
        acc ^= v.x ^ v.y ^ v.z ^ v.w ^ uint(srow[b]);
    }
    acc = simd_sum(acc);
    if (lane == 0) O[row] = float(acc);
}
// row-mapped 4 B/lane, unrolled x4, same grid as the batched matvec
kernel void load_row4(device const uchar* Pool [[buffer(0)]], device float* O [[buffer(1)]],
                      constant MatvecParams& p [[buffer(2)]], constant PoolParams& pp [[buffer(3)]],
                      uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
                      uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tgid.x * nsg + sgid;
    if (row >= p.N || tgid.y >= 10u) return;
    const uint words = p.K / 8u;
    device const uchar* base = Pool + tgid.y * pp.span;
    device const uint* wrow = reinterpret_cast<device const uint*>(base + pp.wOff) + ulong(row) * words;
    device const uchar* srow = base + pp.sOff + ulong(row) * (p.K / 32u);
    uint a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    uint wi = lane;
    for (; wi + 96u < words; wi += 128u) {
        a0 ^= wrow[wi] ^ uint(srow[wi >> 2]);
        a1 ^= wrow[wi + 32u] ^ uint(srow[(wi >> 2) + 8u]);
        a2 ^= wrow[wi + 64u] ^ uint(srow[(wi >> 2) + 16u]);
        a3 ^= wrow[wi + 96u] ^ uint(srow[(wi >> 2) + 24u]);
    }
    for (; wi < words; wi += 32u) a0 ^= wrow[wi] ^ uint(srow[wi >> 2]);
    uint acc = simd_sum(a0 ^ a1 ^ a2 ^ a3);
    if (lane == 0) O[row] = float(acc);
}

struct ActParams { uint n; float c; };
kernel void ffn_act_probe(device float* h [[buffer(0)]], constant ActParams& p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const float x = h[i];
    const float y = p.c > 0.0f ? p.c * tanh(x / p.c) : x;
    const float r = max(y, 0.0f);
    h[i] = r * r;
}
)METAL";

static double med(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static void writeDump(const std::string& dir, const std::string& name, const void* p, size_t n) {
    if (dir.empty()) return;
    std::ofstream f(dir + "/" + name + ".bin", std::ios::binary);
    f.write((const char*)p, std::streamsize(n));
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string root = ".", dump = "", kfile = "kernels/mxfp4/mxfp4_kernels.metal";
        uint32_t NSG = 4, RKB = 1; bool realpool = false, nocopy = false, spread = false, xhost = false, yhost = false; float xscale = 1.f;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--dump" && i + 1 < argc) dump = argv[++i];
            else if (a == "--nsg" && i + 1 < argc) NSG = uint32_t(atoi(argv[++i]));
            else if (a == "--rkb" && i + 1 < argc) RKB = uint32_t(atoi(argv[++i]));
            else if (a == "--kernels" && i + 1 < argc) kfile = argv[++i];
            else if (a == "--realpool") realpool = true;
            else if (a == "--nocopy") nocopy = true;
            else if (a == "--spread") spread = true;
            else if (a == "--xhost") xhost = true;
            else if (a == "--yhost") yhost = true;
            else if (a == "--xscale" && i + 1 < argc) xscale = float(atof(argv[++i]));
            else root = a;
        }
        if (NSG < 1 || NSG > 16) { std::fprintf(stderr, "bad nsg\n"); return 2; }
        if (!dump.empty()) { std::string cmd = "mkdir -p '" + dump + "'"; if (std::system(cmd.c_str())) {} }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { std::fprintf(stderr, "no Metal device\n"); return 1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        NSError* err = nil;

        const std::string kpath = root + "/" + kfile;
        NSString* src = [NSString stringWithContentsOfFile:@(kpath.c_str())
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) { std::fprintf(stderr, "cannot read %s\n", kpath.c_str()); return 1; }
        id<MTLLibrary> klib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!klib) { std::fprintf(stderr, "kernel compile: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLLibrary> llib = [dev newLibraryWithSource:@(kLoadOnlySrc) options:opts error:&err];
        if (!llib) { std::fprintf(stderr, "load-only compile: %s\n", err.localizedDescription.UTF8String); return 1; }
        auto psoFrom = [&](id<MTLLibrary> lib, const char* n) {
            id<MTLFunction> fn = [lib newFunctionWithName:@(n)];
            if (!fn) { std::fprintf(stderr, "probe: no kernel %s\n", n); std::exit(1); }
            NSError* e = nil;
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
            if (!p) { std::fprintf(stderr, "probe: pso %s: %s\n", n, e.localizedDescription.UTF8String); std::exit(1); }
            return p;
        };
        auto psoK = [&](const char* n) { return psoFrom(klib, n); };
        auto psoL = [&](const char* n) { return psoFrom(llib, n); };

        // ---- synthetic expert pool (936 MB, deterministic bytes) ----
        const uint64_t stride = spread ? ((uint64_t(24) << 30) / uint64_t(kSpans)) / 16384u * 16384u : kSpan;
        const size_t poolBytes = spread ? size_t(stride) * size_t(kSpans) : size_t(kSpans) * kSpan;
        id<MTLBuffer> Pool = nil;
        if (nocopy || spread) {
            void* mem = mmap(nullptr, poolBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (mem == MAP_FAILED) { std::fprintf(stderr, "mmap failed\n"); return 1; }
            Pool = [dev newBufferWithBytesNoCopy:mem length:poolBytes options:MTLResourceStorageModeShared deallocator:nil];
        } else {
            Pool = [dev newBufferWithLength:poolBytes options:MTLResourceStorageModeShared];
        }
        if (!Pool) { std::fprintf(stderr, "pool alloc failed\n"); return 1; }
        if (realpool) {
            std::ifstream rf("/Users/razvan-constantinbotezatu/nemo-engine/weights/experts.bin", std::ios::binary);
            if (!rf) { std::fprintf(stderr, "cannot open real experts.bin\n"); return 1; }
            rf.read((char*)Pool.contents, std::streamsize(poolBytes));
            if (!rf) { std::fprintf(stderr, "short read\n"); return 1; }
        }
        if (!realpool) {
            // nibble distribution of the real weights (sampled experts.bin): codes 0..15
            static const int kProb[16] = {48,93,84,69,80,64,47,16,48,94,82,69,80,64,47,17};  // /1000
            static int cdf[16];
            int accp = 0;
            for (int i = 0; i < 16; ++i) { accp += kProb[i]; cdf[i] = accp; }
            static uint8_t pat[1u << 20];
            uint64_t s = 0x9E3779B97F4A7C15ull;
            auto next = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return uint32_t(s); };
            auto pick = [&](uint32_t r) {
                const int t = int(r % uint32_t(accp));
                for (int i = 0; i < 16; ++i) if (t < cdf[i]) return uint8_t(i);
                return uint8_t(0);
            };
            for (size_t i = 0; i < sizeof pat; ++i) pat[i] = uint8_t(pick(next()) | (pick(next()) << 4));
            uint8_t* pool = (uint8_t*)Pool.contents;
            for (int sp = 0; sp < kSpans; ++sp) {
                uint8_t* base = pool + size_t(sp) * size_t(stride);
                for (size_t off = 0; off < size_t(kSpan); off += sizeof pat) {
                    const size_t n = std::min(sizeof pat, size_t(kSpan) - off);
                    std::memcpy(base + off, pat, n);
                }
                for (uint64_t i = 0; i < 98304; ++i) {
                    base[kW1S + i] = uint8_t(120 + ((i * 7 + sp * 3) % 2));
                    base[kW2S + i] = uint8_t(120 + ((i * 5 + sp) % 2));
                }
            }
        }
        const int kMaxCalls = 80;
        id<MTLBuffer> X = nil;
        if (xhost) {
            void* xm = mmap(nullptr, size_t(kMaxCalls) * 4096 * 4, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            X = [dev newBufferWithBytesNoCopy:xm length:size_t(kMaxCalls) * 4096 * 4 options:MTLResourceStorageModeShared deallocator:nil];
        } else {
            X = [dev newBufferWithLength:size_t(kMaxCalls) * 4096 * 4 options:MTLResourceStorageModeShared];
        }
        id<MTLBuffer> Y = nil, Yref = nil;
        if (yhost) {
            void* ym = mmap(nullptr, size_t(kMaxCalls) * 4096 * 4, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            void* yr = mmap(nullptr, size_t(kMaxCalls) * 4096 * 4, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            Y = [dev newBufferWithBytesNoCopy:ym length:size_t(kMaxCalls) * 4096 * 4 options:MTLResourceStorageModeShared deallocator:nil];
            Yref = [dev newBufferWithBytesNoCopy:yr length:size_t(kMaxCalls) * 4096 * 4 options:MTLResourceStorageModeShared deallocator:nil];
        } else {
            Y = [dev newBufferWithLength:size_t(kMaxCalls) * 4096 * 4 options:MTLResourceStorageModeShared];
            Yref = [dev newBufferWithLength:size_t(kMaxCalls) * 4096 * 4 options:MTLResourceStorageModeShared];
        }
        id<MTLBuffer> Hbuf = [dev newBufferWithLength:size_t(kMaxCalls) * 4096 * 4 options:MTLResourceStorageModeShared];
        {
            float* x = (float*)X.contents;
            uint64_t s = 0x123456789ABCDEFull;
            for (size_t i = 0; i < size_t(kMaxCalls) * 4096; ++i) {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                x[i] = float(int32_t(s >> 16) - 32768) * (1.f / 32768.f) * xscale;
            }
        }
        const uint Threads = 32 * NSG;
        const MTLSize tg = MTLSizeMake(Threads, 1, 1);

        struct Shape { const char* name; uint32_t N, K; uint64_t wOff, sOff; };
        const Shape shapes[2] = {{"w1", 4096, 768, kW1, kW1S}, {"w2", 768, 4096, kW2, kW2S}};

        auto runTimed = [&](id<MTLComputePipelineState> P, std::function<void(id<MTLComputeCommandEncoder>)> enc, int reps) {
            for (int i = 0; i < 4; ++i) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:P];
                enc(e);
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            std::vector<double> ts;
            for (int r = 0; r < reps; ++r) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:P];
                enc(e);
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) { std::fprintf(stderr, "cb failed\n"); std::exit(1); }
                ts.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
            }
            return med(ts);
        };

        // per-layer tables (28 layers) for batched 10-call and grouped tiles
        std::vector<id<MTLBuffer>> callsT[2], tilesT[2][4];
        for (int si = 0; si < 2; ++si) {
            const Shape& sh = shapes[si];
            callsT[si].resize(28);
            for (int l = 0; l < 28; ++l) {
                MatvecCall cs[10];
                for (int e = 0; e < 10; ++e) {
                    const uint64_t sp = uint64_t(l * 10 + e);
                    cs[e] = MatvecCall{sp * stride + sh.wOff, sp * stride + sh.sOff,
                                       uint64_t(e) * sh.K, uint64_t(e) * sh.N};
                }
                callsT[si][l] = [dev newBufferWithBytes:cs length:sizeof cs options:MTLResourceStorageModeShared];
            }
            for (int ti = 0; ti < 4; ++ti) {
                const int TILE = ti == 0 ? 2 : ti == 1 ? 4 : ti == 2 ? 8 : 1;
                tilesT[si][ti].resize(28);
                for (int l = 0; l < 28; ++l) {
                    GroupTile ts2[10];
                    for (int e = 0; e < 10; ++e) {
                        const uint64_t sp = uint64_t(l * 10 + e);
                        ts2[e] = GroupTile{sp * stride + sh.wOff, sp * stride + sh.sOff, uint32_t(e * TILE), uint32_t(TILE)};
                    }
                    tilesT[si][ti][l] = [dev newBufferWithBytes:ts2 length:sizeof ts2 options:MTLResourceStorageModeShared];
                }
            }
        }
        auto mkxy = [&](int nc, uint32_t N, uint32_t K) {
            std::vector<CallXY> v(nc);
            for (int i = 0; i < nc; ++i) v[i] = CallXY{uint64_t(i) * K, uint64_t(i) * N};
            return [dev newBufferWithBytes:v.data() length:nc * sizeof(CallXY) options:MTLResourceStorageModeShared];
        };

        const int kReps = 21;
        std::printf("== NSG=%u streaming pass (28 layers x 10 experts = 280 expert matrices, 467.9 MB/pass/shape) ==\n", NSG);
        double stepBatchedMs[2] = {0, 0};
        const char* gnames[4] = {"t2", "t4", "t8", "t1(t8 kernel)"};
        const int kTile[4] = {2, 4, 8, 1};
        const char* kGroupKernel[4] = {"mxfp4_matvec_f32_grouped_t2", "mxfp4_matvec_f32_grouped_t4",
                                       "mxfp4_matvec_f32_grouped", "mxfp4_matvec_f32_grouped"};
        double groupedMs[2][4] = {};
        for (int si = 0; si < 2; ++si) {
            const Shape& sh = shapes[si];
            const double bytes = double(28.0 * 10 * (double(sh.N) * sh.K / 2 + double(sh.N) * sh.K / 32));
            id<MTLComputePipelineState> Pb = psoK("mxfp4_matvec_f32_batched");
            BatchedMatvecParams bp{sh.N, sh.K, 10};
            const MTLSize gridb = MTLSizeMake((sh.N + NSG * RKB - 1) / (NSG * RKB), 10, 1);
            double ms = runTimed(Pb, [&](id<MTLComputeCommandEncoder> e) {
                for (int l = 0; l < 28; ++l) {
                    [e setBuffer:Pool offset:0 atIndex:0];
                    [e setBuffer:X offset:0 atIndex:1];
                    [e setBuffer:Y offset:0 atIndex:2];
                    [e setBuffer:callsT[si][l] offset:0 atIndex:3];
                    [e setBytes:&bp length:sizeof bp atIndex:4];
                    [e dispatchThreadgroups:gridb threadsPerThreadgroup:tg];
                }
            }, kReps);
            stepBatchedMs[si] = ms;
            std::printf("  %s [%u,%u] batched (10 calls/layer): %.4f ms/pass  %3.0f GB/s  (%.3f ms/layer-dispatch)\n",
                        sh.name, sh.N, sh.K, ms, bytes / (ms * 1e-3) / 1e9, ms / 28);
            for (int ti = 0; ti < 4; ++ti) {
                id<MTLComputePipelineState> Pg = psoK(kGroupKernel[ti]);
                const int TILE = kTile[ti];
                const int NT = 10;
                const int NC = NT * TILE;
                id<MTLBuffer> xyb = mkxy(NC, sh.N, sh.K);
                GroupedMatvecParams gp{sh.N, sh.K, uint32_t(NT)};
                const MTLSize gridg = MTLSizeMake((sh.N + NSG - 1) / NSG, NT, 1);
                double gms = runTimed(Pg, [&](id<MTLComputeCommandEncoder> e) {
                    for (int l = 0; l < 28; ++l) {
                        [e setBuffer:Pool offset:0 atIndex:0];
                        [e setBuffer:X offset:0 atIndex:1];
                        [e setBuffer:Y offset:0 atIndex:2];
                        [e setBuffer:tilesT[si][ti][l] offset:0 atIndex:3];
                        [e setBuffer:xyb offset:0 atIndex:4];
                        [e setBytes:&gp length:sizeof gp atIndex:5];
                        [e dispatchThreadgroups:gridg threadsPerThreadgroup:tg];
                    }
                }, kReps);
                groupedMs[si][ti] = gms;
                std::printf("  %-4s [%u,%u] grouped %-13s (%2d calls/tile): %.4f ms/pass  %3.0f GB/s\n",
                            sh.name, sh.N, sh.K, gnames[ti], TILE, gms, bytes / (gms * 1e-3) / 1e9);
            }
        }
        std::printf("== decode step equivalent (w1 pass + w2 pass): batched %.3f ms\n",
                    stepBatchedMs[0] + stepBatchedMs[1]);

        // ---------- load-only ceilings ----------
        for (int si = 0; si < 2; ++si) {
            const Shape& sh = shapes[si];
            const double total = double(28.0 * 10 * (double(sh.N) * sh.K / 2 + double(sh.N) * sh.K / 32));
            const uint32_t vecPer = sh.N * sh.K / 32;
            const uint32_t vecs10 = vecPer * 10;
            {
                id<MTLComputePipelineState> Pl = psoL("load_pool16");
                const uint32_t nt = (vecs10 / 4 + 255) / 256 * 256;
                PoolParams pp{vecs10, vecPer, uint32_t(stride), uint32_t(sh.wOff), uint32_t(sh.sOff), nt};
                const MTLSize grid = MTLSizeMake(nt / 256, 1, 1);
                double ms = runTimed(Pl, [&](id<MTLComputeCommandEncoder> e) {
                    for (int l = 0; l < 28; ++l) {
                        [e setBuffer:Pool offset:size_t(l) * 10 * size_t(stride) atIndex:0];
                        [e setBuffer:Y offset:0 atIndex:1];
                        [e setBytes:&pp length:sizeof pp atIndex:2];
                        [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }, kReps);
                std::printf("  %-4s load-only pool-flat16 U4 (28 disp): %.4f ms/pass %3.0f GB/s\n", sh.name, ms,
                            total / (ms * 1e-3) / 1e9);
            }
            for (int w16 = 0; w16 < 2; ++w16) {
                id<MTLComputePipelineState> Pl = psoL(w16 ? "load_row16" : "load_row4");
                MatvecParams mp{sh.N, sh.K};
                PoolParams pp{vecs10, vecPer, uint32_t(stride), uint32_t(sh.wOff), uint32_t(sh.sOff), 0};
                const MTLSize grid = MTLSizeMake((sh.N + NSG - 1) / NSG, 10, 1);
                double ms = runTimed(Pl, [&](id<MTLComputeCommandEncoder> e) {
                    for (int l = 0; l < 28; ++l) {
                        [e setBuffer:Pool offset:size_t(l) * 10 * size_t(stride) atIndex:0];
                        [e setBuffer:Y offset:0 atIndex:1];
                        [e setBytes:&mp length:sizeof mp atIndex:2];
                        [e setBytes:&pp length:sizeof pp atIndex:3];
                        [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                    }
                }, kReps);
                std::printf("  %-4s load-only row-mapped %s: %.4f ms/pass %3.0f GB/s\n", sh.name,
                            w16 ? "16B/lane" : " 4B/lane", ms, total / (ms * 1e-3) / 1e9);
            }
        }

        // ---------- real-layer simulation: w1 -> ffn_act -> w2 per layer ----------
        {
            id<MTLComputePipelineState> Pw1 = psoK("mxfp4_matvec_f32_batched");
            id<MTLComputePipelineState> Pa = psoL("ffn_act_probe");
            const Shape& s1 = shapes[0];
            const Shape& s2 = shapes[1];
            std::vector<id<MTLBuffer>> c1same(28), c1dist(28), c2(28);
            for (int l = 0; l < 28; ++l) {
                MatvecCall as[10], ad[10], b[10];
                for (int e = 0; e < 10; ++e) {
                    const uint64_t sp = uint64_t(l * 10 + e);
                    as[e] = MatvecCall{sp * stride + s1.wOff, sp * stride + s1.sOff, 0, uint64_t(e) * 4096};
                    ad[e] = MatvecCall{sp * stride + s1.wOff, sp * stride + s1.sOff, uint64_t(e) * s1.K, uint64_t(e) * 4096};
                    b[e]  = MatvecCall{sp * stride + s2.wOff, sp * stride + s2.sOff, uint64_t(e) * 4096, uint64_t(e) * s2.N};
                }
                c1same[l] = [dev newBufferWithBytes:as length:sizeof as options:MTLResourceStorageModeShared];
                c1dist[l] = [dev newBufferWithBytes:ad length:sizeof ad options:MTLResourceStorageModeShared];
                c2[l] = [dev newBufferWithBytes:b length:sizeof b options:MTLResourceStorageModeShared];
            }
            BatchedMatvecParams p1{s1.N, s1.K, 10}, p2{s2.N, s2.K, 10};
            ActParams ap{10u * 4096u, 16.f};
            const MTLSize g1 = MTLSizeMake((s1.N + NSG * RKB - 1) / (NSG * RKB), 10, 1);
            const MTLSize g2 = MTLSizeMake((s2.N + NSG * RKB - 1) / (NSG * RKB), 10, 1);
            const MTLSize gf = MTLSizeMake((10 * 4096 + 63) / 64, 1, 1);
            // separate encoder per layer (engine op-timing encodes one encoder per op)
            {
                std::vector<double> ts;
                for (int rep = 0; rep < 25; ++rep) {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    for (int l = 0; l < 28; ++l) {
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        [e setComputePipelineState:Pw1];
                        [e setBuffer:Pool offset:0 atIndex:0];
                        [e setBuffer:X offset:0 atIndex:1];
                        [e setBuffer:Hbuf offset:0 atIndex:2];
                        [e setBuffer:c1same[l] offset:0 atIndex:3];
                        [e setBytes:&p1 length:sizeof p1 atIndex:4];
                        [e dispatchThreadgroups:g1 threadsPerThreadgroup:tg];
                        [e setComputePipelineState:Pa];
                        [e setBuffer:Hbuf offset:0 atIndex:0];
                        [e setBytes:&ap length:sizeof ap atIndex:1];
                        [e dispatchThreadgroups:gf threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [e setComputePipelineState:Pw1];
                        [e setBuffer:Pool offset:0 atIndex:0];
                        [e setBuffer:Hbuf offset:0 atIndex:1];
                        [e setBuffer:Y offset:0 atIndex:2];
                        [e setBuffer:c2[l] offset:0 atIndex:3];
                        [e setBytes:&p2 length:sizeof p2 atIndex:4];
                        [e dispatchThreadgroups:g2 threadsPerThreadgroup:tg];
                        [e endEncoding];
                    }
                    [cb commit]; [cb waitUntilCompleted];
                    if (rep >= 4) ts.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
                }
                std::sort(ts.begin(), ts.end());
                const double ms = ts[ts.size() / 2];
                std::printf("  real-layer sim SEPARATE encoder/layer: %.4f ms/pass (%.1f us/layer)\n", ms, ms * 1000.0 / 28.0);
            }
            for (int same = 1; same >= 0; --same) {
                double ms = runTimed(Pw1, [&](id<MTLComputeCommandEncoder> e) {
                    for (int l = 0; l < 28; ++l) {
                        [e setComputePipelineState:Pw1];
                        [e setBuffer:Pool offset:0 atIndex:0];
                        [e setBuffer:X offset:0 atIndex:1];
                        [e setBuffer:Hbuf offset:0 atIndex:2];
                        [e setBuffer:(same ? c1same[l] : c1dist[l]) offset:0 atIndex:3];
                        [e setBytes:&p1 length:sizeof p1 atIndex:4];
                        [e dispatchThreadgroups:g1 threadsPerThreadgroup:tg];
                        [e setComputePipelineState:Pa];
                        [e setBuffer:Hbuf offset:0 atIndex:0];
                        [e setBytes:&ap length:sizeof ap atIndex:1];
                        [e dispatchThreadgroups:gf threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [e setComputePipelineState:Pw1];
                        [e setBuffer:Pool offset:0 atIndex:0];
                        [e setBuffer:Hbuf offset:0 atIndex:1];
                        [e setBuffer:Y offset:0 atIndex:2];
                        [e setBuffer:c2[l] offset:0 atIndex:3];
                        [e setBytes:&p2 length:sizeof p2 atIndex:4];
                        [e dispatchThreadgroups:g2 threadsPerThreadgroup:tg];
                    }
                }, kReps);
                std::printf("  real-layer sim (w1+ffn_act+w2, w1 shared x=%d): %.4f ms/pass (%.1f us/layer)\n",
                            same, ms, ms * 1000.0 / 28.0);
            }
        }

        // ---------- bitwise checks + dumps ----------
        auto runBatched = [&](const Shape& sh, const std::vector<MatvecCall>& cs, id<MTLBuffer> out) {
            id<MTLComputePipelineState> P = psoK("mxfp4_matvec_f32_batched");
            BatchedMatvecParams bp{sh.N, sh.K, uint32_t(cs.size())};
            id<MTLBuffer> cb = [dev newBufferWithBytes:cs.data() length:cs.size() * sizeof(MatvecCall) options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> c = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
            [e setComputePipelineState:P];
            [e setBuffer:Pool offset:0 atIndex:0];
            [e setBuffer:X offset:0 atIndex:1];
            [e setBuffer:out offset:0 atIndex:2];
            [e setBuffer:cb offset:0 atIndex:3];
            [e setBytes:&bp length:sizeof bp atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake((sh.N + NSG * RKB - 1) / (NSG * RKB), cs.size(), 1) threadsPerThreadgroup:tg];
            [e endEncoding]; [c commit]; [c waitUntilCompleted];
        };
        const char* kDumpNames[4] = {"grouped_t2", "grouped_t4", "grouped_t8", "grouped_t1"};
        std::printf("== bitwise checks (grouped variants vs batched on the same call list) ==\n");
        for (int si = 0; si < 2; ++si) {
            const Shape& sh = shapes[si];
            for (int ti = 0; ti < 4; ++ti) {
                const int TILE = kTile[ti];
                const int NC = 16;
                const int NT = (NC + TILE - 1) / TILE;
                std::vector<MatvecCall> cs(NC);
                std::vector<CallXY> xy(NC);
                std::vector<GroupTile> ts;
                for (int c2 = 0; c2 < NC; ++c2) {
                    const int expert = c2 / TILE;
                    const uint64_t sp = uint64_t(expert % 10);
                    cs[c2] = MatvecCall{sp * stride + sh.wOff, sp * stride + sh.sOff,
                                        uint64_t(c2) * sh.K, uint64_t(c2) * sh.N};
                    xy[c2] = CallXY{uint64_t(c2) * sh.K, uint64_t(c2) * sh.N};
                }
                for (int t2 = 0; t2 < NT; ++t2) {
                    const int c0 = t2 * TILE, n = std::min(TILE, NC - c0);
                    const uint64_t sp = uint64_t((c0 / TILE) % 10);
                    ts.push_back(GroupTile{sp * stride + sh.wOff, sp * stride + sh.sOff, uint32_t(c0), uint32_t(n)});
                }
                id<MTLBuffer> yb = [dev newBufferWithLength:size_t(NC) * sh.N * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> ab = [dev newBufferWithLength:size_t(NC) * sh.N * 4 options:MTLResourceStorageModeShared];
                runBatched(sh, cs, Yref);
                id<MTLComputePipelineState> Pg = psoK(kGroupKernel[ti]);
                id<MTLBuffer> tb = [dev newBufferWithBytes:ts.data() length:ts.size() * sizeof(GroupTile) options:MTLResourceStorageModeShared];
                id<MTLBuffer> xyb = [dev newBufferWithBytes:xy.data() length:xy.size() * sizeof(CallXY) options:MTLResourceStorageModeShared];
                GroupedMatvecParams gp{sh.N, sh.K, uint32_t(NT)};
                id<MTLCommandBuffer> c = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                [e setComputePipelineState:Pg];
                [e setBuffer:Pool offset:0 atIndex:0];
                [e setBuffer:X offset:0 atIndex:1];
                [e setBuffer:yb offset:0 atIndex:2];
                [e setBuffer:tb offset:0 atIndex:3];
                [e setBuffer:xyb offset:0 atIndex:4];
                [e setBytes:&gp length:sizeof gp atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake((sh.N + NSG - 1) / NSG, NT, 1) threadsPerThreadgroup:tg];
                [e endEncoding]; [c commit]; [c waitUntilCompleted];
                const size_t obytes = size_t(NC) * sh.N * 4;
                const bool same = std::memcmp(yb.contents, Yref.contents, obytes) == 0;
                std::printf("  %-4s %-13s vs batched (%d calls, %d tiles): bitwise %s\n", sh.name,
                            kDumpNames[ti], NC, NT, same ? "yes" : "NO");
                writeDump(dump, std::string(sh.name) + "_batched", Yref.contents, obytes);
                writeDump(dump, std::string(sh.name) + "_" + kDumpNames[ti], yb.contents, obytes);
                (void)ab;
            }
        }
        std::printf("done\n");
    }
    return 0;
}
