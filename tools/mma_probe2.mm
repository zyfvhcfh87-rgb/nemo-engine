// Prefill dense-matmul probe v2 (prefill-mma round): MPP matmul2d kernels of
// tools/mma_probe2.metal (split-K, double buffering, fp8) vs the current TB=8 wide kernels.
//
//   clang++ -std=c++17 -O2 -fobjc-arc tools/mma_probe2.mm -framework Foundation -framework Metal -o build/mma_probe2
//   build/mma_probe2 [repo root] [i8|f8|all] [n]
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
        const std::string which = argc > 2 ? argv[2] : "all";
        const int only_n = argc > 3 ? std::atoi(argv[3]) : 0;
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
        id<MTLLibrary> mma = compile(slurp(root + "/tools/mma_probe2.metal"), true);
        auto pso = [&](id<MTLLibrary> lib, const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) { std::fprintf(stderr, "no kernel %s\n", name); std::exit(1); }
            NSError* e2 = nil;
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e2];
            if (!p) { std::fprintf(stderr, "pso %s: %s\n", name, e2.localizedDescription.UTF8String); std::exit(1); }
            return p;
        };
        id<MTLComputePipelineState> red = pso(mma, "mma_reduce");
        struct K { std::string name; uint32_t TM, TN, splits; };
        std::mt19937 rng(7);
        struct Shape { int rows, cols; bool f8; };
        const Shape shapes[] = {{9216, 3072, false}, {3072, 3072, false}, {4608, 3072, false}, {1536, 3072, false},
                                {3072, 1536, false}, {768, 3072, false},  {3072, 768, false},  {4096, 3072, true},
                                {3072, 4096, true},  {12288, 3072, true}, {3072, 12288, true}, {512, 3072, true}};
        std::vector<int> ns = {64, 37, 512};
        if (only_n) ns = {only_n};
        for (const Shape& sh : shapes) {
            if ((which == "i8" && sh.f8) || (which == "f8" && !sh.f8)) continue;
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
                        if (((c >> 3) & 15) > 12) c &= 0xE7;   // keep |w| moderate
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
            const int nmax = 512;
            id<MTLBuffer> X = [dev newBufferWithLength:size_t(nmax) * size_t(C) * 4 options:MTLResourceStorageModeShared];
            for (int j = 0; j < nmax * C; ++j) ((float*)X.contents)[j] = nd(rng);
            const size_t ybytes = size_t(nmax) * size_t(R) * 4;
            id<MTLBuffer> Yref = [dev newBufferWithLength:ybytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> Y = [dev newBufferWithLength:ybytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> P = [dev newBufferWithLength:ybytes * 8 options:MTLResourceStorageModePrivate];
            id<MTLComputePipelineState> bpso = pso(base, sh.f8 ? "dense_matvec_fp8_wide_t8" : "dense_matvec_i8_wide_t8");
            std::vector<K> ks;
            if (!sh.f8) {
                for (const char* nm : {"i8_64x64_k32_db", "i8_64x32_k32_db", "i8_64x32_k32", "i8x32_64x32_k32_db", "i8x32_64x64_k32_db"}) {
                    const uint32_t TN = std::strstr(nm, "x32_") ? 32 : 64;
                    for (uint32_t s : {1u, 2u, 4u, 8u}) ks.push_back({nm, 64, TN, s});
                }
            } else {
                for (const char* nm : {"f8b_64x64_k32_db", "f8x32_64x64_k32_db"}) {
                    const uint32_t TN = std::strstr(nm, "x32_") ? 32 : 64;
                    for (uint32_t s : {1u, 2u, 4u, 8u}) ks.push_back({nm, 64, TN, s});
                }
            }
            for (int n : ns) {
                const DenseParams prm{uint32_t(R), uint32_t(C), uint32_t(n), uint32_t(R), uint32_t(s_cols)};
                auto time = [&](auto&& enc) {
                    std::vector<double> t;
                    for (int rep = 0; rep < 5; ++rep) {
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
                std::printf("%s %5dx%-5d n=%3d | base %.3f ms\n", sh.f8 ? "f8" : "i8", R, C, n, base_ms);
                for (const K& k : ks) {
                    if (C % (k.splits * 32)) continue;
                    id<MTLComputePipelineState> kp = pso(mma, k.name.c_str());
                    const MmaParams mp{uint32_t(R), uint32_t(C), uint32_t(n), uint32_t(R), uint32_t(s_cols), uint32_t(C / k.splits)};
                    const RedParams rp{uint32_t(n * R / 4), k.splits};
                    std::memset(Y.contents, 0, ybytes);
                    const double ms = time([&](id<MTLComputeCommandEncoder> e, int i) {
                        [e setComputePipelineState:kp];
                        [e setBuffer:Ws[size_t(i)] offset:0 atIndex:0];
                        [e setBuffer:S offset:0 atIndex:1];
                        [e setBuffer:X offset:0 atIndex:2];
                        [e setBuffer:(k.splits > 1 ? P : Y) offset:0 atIndex:3];
                        [e setBytes:&mp length:sizeof mp atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake((R + k.TN - 1) / k.TN, (n + k.TM - 1) / k.TM, k.splits)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        if (k.splits > 1) {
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
                    const double tf = 2.0 * n * double(R) * C / (ms * 1e-3) / 1e12;
                    std::printf("    %-18s split %u: %.3f ms (%.2fx, %.1f TF, rel %.1e)\n", k.name.c_str(), k.splits, ms, base_ms / ms, tf,
                                std::sqrt(d2 / std::max(r2, 1e-30)));
                }
                std::fflush(stdout);
            }
        }
    }
    return 0;
}
