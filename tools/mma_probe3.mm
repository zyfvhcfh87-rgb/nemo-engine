// Prefill-mma probe v3: the production kernels/backend/mma_kernels.metal variants (fp16 x,
// hi + lo x) vs the TB = 8 wide kernels, on the real dense shapes, production split-K rule.
// (A third int8 variant -- codes straight into the tensor op, exact, scale applied to each
// block's partial sums -- measured 2.2x / 2.8x (with hi + lo) the fp16 kernel's time; dropped,
// REPORT-prefill-mma.md.)
//
//   clang++ -std=c++17 -O2 -fobjc-arc tools/mma_probe3.mm -framework Foundation -framework Metal -o build/mma_probe3
//   build/mma_probe3 [repo root] [n] [idle_us]
// idle_us > 0: one command buffer per call, the host idles idle_us between them (GPU clock
// ramp after an idle gap, the in-model wq / wk slowdown of REPORT-prefill-mma.md §2); 0 =
// one command buffer for the whole pool (default).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <unistd.h>

struct DenseParams { uint32_t rows, cols, n, s_rows, s_cols; };
struct MmaParams { uint32_t rows, cols, n, s_rows, s_cols, klen; };
struct RedParams { uint32_t count, splits; };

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

int main(int argc, char** argv) {
    @autoreleasepool {
        const std::string root = argc > 1 ? argv[1] : ".";
        const int n = argc > 2 ? std::atoi(argv[2]) : 64;
        const int idle_us = argc > 3 ? std::atoi(argv[3]) : 0;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        auto compile = [&](const std::string& src, bool v4) {
            MTLCompileOptions* o = [MTLCompileOptions new];
            o.mathMode = MTLMathModeSafe;
            if (v4) o.languageVersion = MTLLanguageVersion4_0;
            NSError* err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:o error:&err];
            if (!lib) { std::fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String); std::exit(1); }
            return lib;
        };
        id<MTLLibrary> base = compile(slurp(root + "/kernels/backend/backend_kernels.metal"), false);
        id<MTLLibrary> mma = compile(slurp(root + "/kernels/backend/mma_kernels.metal"), true);
        auto pso = [&](id<MTLLibrary> lib, const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) { std::fprintf(stderr, "no kernel %s\n", name); std::exit(1); }
            NSError* e2 = nil;
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e2];
            if (!p) { std::fprintf(stderr, "pso %s: %s\n", name, e2.localizedDescription.UTF8String); std::exit(1); }
            return p;
        };
        id<MTLComputePipelineState> red = pso(mma, "dense_mma_reduce4");
        std::mt19937 rng(7);
        struct Shape { int rows, cols; bool f8; };
        const Shape shapes[] = {{9216, 3072, false}, {3072, 3072, false}, {4608, 3072, false}, {1536, 3072, false},
                                {3072, 1536, false}, {768, 3072, false},  {3072, 768, false},  {4096, 3072, true},
                                {3072, 4096, true},  {12288, 3072, true}, {3072, 12288, true}};
        double tot_base = 0;
        std::vector<std::pair<std::string, double>> tot;
        for (const Shape& sh : shapes) {
            const int R = sh.rows, C = sh.cols;
            const size_t wbytes = size_t(R) * size_t(C);
            const int pool = int(std::max<size_t>(3, (512ull << 20) / wbytes));
            std::vector<id<MTLBuffer>> Ws;
            std::normal_distribution<float> nd(0.f, 1.f);
            for (int i = 0; i < pool; ++i) {
                id<MTLBuffer> b = [dev newBufferWithLength:wbytes options:MTLResourceStorageModeShared];
                uint8_t* w = (uint8_t*)b.contents;
                for (size_t j = 0; j < wbytes; ++j) {
                    if (sh.f8) {
                        uint8_t c = uint8_t(rng());
                        if ((c & 0x7f) == 0x7f) c = 0x3c;
                        if (((c >> 3) & 15) > 12) c &= 0xE7;
                        w[j] = c;
                    } else {
                        w[j] = uint8_t(int8_t(std::clamp(int(std::lround(nd(rng) * 40.f)), -127, 127)));
                    }
                }
                Ws.push_back(b);
            }
            const int bn = sh.f8 ? 32 : 128, s_cols = C / bn;
            id<MTLBuffer> S = [dev newBufferWithLength:size_t(R) * size_t(s_cols) * 4 options:MTLResourceStorageModeShared];
            for (int j = 0; j < R * s_cols; ++j)
                ((float*)S.contents)[j] = sh.f8 ? std::ldexp(1.f, -12 + int(rng() % 4)) : 1e-3f * (1.f + float(rng() % 1000) / 1000.f);
            id<MTLBuffer> X = [dev newBufferWithLength:size_t(n) * size_t(C) * 4 options:MTLResourceStorageModeShared];
            for (int j = 0; j < n * C; ++j) ((float*)X.contents)[j] = nd(rng);
            const size_t ybytes = size_t(n) * size_t(R) * 4;
            id<MTLBuffer> Yref = [dev newBufferWithLength:ybytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> Y = [dev newBufferWithLength:ybytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> P = [dev newBufferWithLength:ybytes * 8 options:MTLResourceStorageModePrivate];
            id<MTLComputePipelineState> bpso = pso(base, sh.f8 ? "dense_matvec_fp8_wide_t8" : "dense_matvec_i8_wide_t8");
            const DenseParams prm{uint32_t(R), uint32_t(C), uint32_t(n), uint32_t(R), uint32_t(s_cols)};
            auto time = [&](auto&& enc) {
                std::vector<double> t;
                for (int rep = 0; rep < 7; ++rep) {
                    if (idle_us > 0) {   // one call per command buffer, host idle in between
                        double sum = 0;
                        for (int i = 0; i < pool; ++i) {
                            usleep(useconds_t(idle_us));
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                            enc(e, i);
                            [e endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                            if (cb.status != MTLCommandBufferStatusCompleted) return -1.0;
                            sum += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                        }
                        if (rep > 0) t.push_back(sum / pool);
                        continue;
                    }
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    for (int i = 0; i < pool; ++i) enc(e, i);
                    [e endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) return -1.0;
                    if (rep > 0) t.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3 / pool);
                }
                return med(t);
            };
            const double base_ms = time([&](id<MTLComputeCommandEncoder> e, int i) {
                [e setComputePipelineState:bpso];
                [e setBuffer:Ws[size_t(i)] offset:0 atIndex:0];
                [e setBuffer:S offset:0 atIndex:1];
                [e setBuffer:X offset:0 atIndex:2];
                [e setBuffer:Yref offset:0 atIndex:3];
                [e setBytes:&prm length:sizeof prm atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake((R + 7) / 8, (n + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
            tot_base += base_ms;
            std::printf("%s %5dx%-5d n=%3d | TB8 %.3f ms\n", sh.f8 ? "f8" : "i8", R, C, n, base_ms);
            // production split rule (backend_metal.mm mma_matmul)
            const uint32_t tiles = uint32_t(R + 63) / 64;
            uint32_t splits = 1;
            while (splits < 8 && tiles * splits < 128 && (uint32_t(C) / (2 * splits)) % 32 == 0 && uint32_t(C) / (2 * splits) >= 64) splits *= 2;
            std::vector<const char*> ks = sh.f8 ? std::vector<const char*>{"dense_mma_fp8", "dense_mma_fp8_xs"}
                                                : std::vector<const char*>{"dense_mma_i8", "dense_mma_i8_xs"};
            for (const char* kn : ks) {
                id<MTLComputePipelineState> kp = pso(mma, kn);
                const MmaParams mp{uint32_t(R), uint32_t(C), uint32_t(n), uint32_t(R), uint32_t(s_cols), uint32_t(C) / splits};
                const RedParams rp{uint32_t(n * R / 4), splits};
                std::memset(Y.contents, 0, ybytes);
                const double ms = time([&](id<MTLComputeCommandEncoder> e, int i) {
                    [e setComputePipelineState:kp];
                    [e setBuffer:Ws[size_t(i)] offset:0 atIndex:0];
                    [e setBuffer:S offset:0 atIndex:1];
                    [e setBuffer:X offset:0 atIndex:2];
                    [e setBuffer:(splits > 1 ? P : Y) offset:0 atIndex:3];
                    [e setBytes:&mp length:sizeof mp atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(tiles, uint32_t(n + 63) / 64, splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (splits > 1) {
                        [e setComputePipelineState:red];
                        [e setBuffer:P offset:0 atIndex:0];
                        [e setBuffer:Y offset:0 atIndex:1];
                        [e setBytes:&rp length:sizeof rp atIndex:2];
                        [e dispatchThreadgroups:MTLSizeMake((rp.count + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                });
                double d2 = 0, r2 = 0;
                const float* a = (const float*)Y.contents;
                const float* b = (const float*)Yref.contents;
                for (size_t j = 0; j < size_t(n) * size_t(R); ++j) {
                    const double d = double(a[j]) - double(b[j]);
                    d2 += d * d;
                    r2 += double(b[j]) * double(b[j]);
                }
                bool found = false;
                for (auto& t : tot) if (t.first == kn) { t.second += ms; found = true; }
                if (!found) tot.push_back({kn, ms});
                std::printf("    %-18s split %u: %.3f ms (%.2fx TB8, %.1f TF, rel-L2 vs TB8 %.1e)\n", kn, splits, ms, base_ms / ms,
                            2.0 * n * double(R) * C / (ms * 1e-3) / 1e12, std::sqrt(d2 / std::max(r2, 1e-30)));
            }
            std::fflush(stdout);
        }
        std::printf("sum over shapes: TB8 %.3f ms", tot_base);
        for (auto& t : tot) std::printf(" | %s %.3f", t.first.c_str(), t.second);
        std::printf("\n");
    }
    return 0;
}
