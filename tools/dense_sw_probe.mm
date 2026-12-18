// Small-n dense projection probe (spec-decode round, REPORT-spec-decode.md §2). No model, no
// weights: synthetic BF16 / FP8 matrices in a pool larger than the GPU caches, streamed once
// per pass like a decode / verify step streams the model's projections.
//
//   clang++ -std=c++17 -O2 -fobjc-arc tools/dense_sw_probe.mm -framework Foundation -framework Metal -o build/dense_sw_probe
//   build/dense_sw_probe [repo root]
//
// For each dtype, shape and n in {1,2,3,4,8}: median GPU ms per matrix of
//   plain   dense_matvec_*   (grid y = n; what decode uses at n = 1)
//   tiled   dense_matmul_*_t (DENSE_TILE 8; what verify / prefill use at n > 1)
//   swTB    dense_matmul_*_sw{1,2,4,8} (shuffle-wide), TB = smallest tile >= min(n, 8)
// and checks swTB == plain bitwise for every output.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

struct DenseParams { uint32_t rows, cols, n, s_rows, s_cols; };

static double med(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    @autoreleasepool {
        const std::string root = argc > 1 ? argv[1] : ".";
        std::ifstream f(root + "/kernels/backend/backend_kernels.metal");
        if (!f) { std::fprintf(stderr, "cannot read kernels/backend/backend_kernels.metal under %s\n", root.c_str()); return 1; }
        std::stringstream ss;
        ss << f.rdbuf();
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:ss.str().c_str()] options:opts error:&err];
        if (!lib) { std::fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String); return 1; }
        auto pso = [&](const char* name) {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) { std::fprintf(stderr, "no kernel %s\n", name); std::exit(1); }
            NSError* e2 = nil;
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e2];
            if (!p) { std::fprintf(stderr, "pso %s\n", name); std::exit(1); }
            return p;
        };
        std::mt19937 rng(7);
        struct Shape { int rows, cols; };
        const Shape shapes[] = {{3072, 3072}, {1536, 3072}, {3072, 1536}, {4096, 3072}, {512, 3072}};
        const char* dts[] = {"bf16", "fp8"};
        const int ns[] = {1, 2, 3, 4};
        for (const char* dt : dts) {
            const bool bf = std::strcmp(dt, "bf16") == 0;
            const size_t es = bf ? 2 : 1;
            for (const Shape& sh : shapes) {
                const size_t wbytes = size_t(sh.rows) * size_t(sh.cols) * es;
                const int pool = int(std::max<size_t>(4, (384ull << 20) / wbytes));   // > SLC
                std::vector<id<MTLBuffer>> Ws;
                for (int i = 0; i < pool; ++i) {
                    id<MTLBuffer> b = [dev newBufferWithLength:wbytes options:MTLResourceStorageModeShared];
                    uint8_t* p = (uint8_t*)b.contents;
                    if (bf) {
                        uint16_t* w = (uint16_t*)p;
                        std::normal_distribution<float> nd(0.f, 0.05f);
                        for (size_t j = 0; j < wbytes / 2; ++j) { float x = nd(rng); uint32_t u; std::memcpy(&u, &x, 4); w[j] = uint16_t(u >> 16); }
                    } else {
                        for (size_t j = 0; j < wbytes; ++j) { uint8_t c = uint8_t(rng()); if ((c & 0x7f) == 0x7f) c = 0x3c; p[j] = c; }
                    }
                    Ws.push_back(b);
                }
                const int s_rows = sh.rows, s_cols = sh.cols / 32;
                id<MTLBuffer> S = [dev newBufferWithLength:size_t(s_rows) * size_t(s_cols) * 4 options:MTLResourceStorageModeShared];
                {
                    float* s = (float*)S.contents;
                    for (int j = 0; j < s_rows * s_cols; ++j) s[j] = std::ldexp(1.f, int(rng() % 8) - 10);
                }
                id<MTLBuffer> X = [dev newBufferWithLength:size_t(8) * size_t(sh.cols) * 4 options:MTLResourceStorageModeShared];
                {
                    float* x = (float*)X.contents;
                    std::normal_distribution<float> nd(0.f, 1.f);
                    for (int j = 0; j < 8 * sh.cols; ++j) x[j] = nd(rng);
                }
                const size_t ybytes = size_t(8) * size_t(sh.rows) * 4;
                id<MTLBuffer> Yref = [dev newBufferWithLength:ybytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> Y = [dev newBufferWithLength:ybytes options:MTLResourceStorageModeShared];
                for (int n : ns) {
                    const int tb = n <= 1 ? 1 : n <= 2 ? 2 : 4;
                    struct K { std::string label, name; int tile; uint32_t nsg, R; };
                    std::vector<K> ks = {{"plain", bf ? "dense_matvec_bf16" : "dense_matvec_fp8", 1, 4, 1},
                                         {"tiled", bf ? "dense_matmul_bf16_t" : "dense_matmul_fp8_t", 8, 4, 1}};
                    const int Rs[] = {1, 2, 4};
                    for (int R : Rs) {
                        if (tb == 1 && R == 4) continue;
                        char nm[64];
                        std::snprintf(nm, sizeof nm, "dense_matmul_%s_sw%dr%d", dt, tb, R);
                        ks.push_back({"sw" + std::to_string(tb) + "r" + std::to_string(R), nm, tb, 4, uint32_t(R)});
                    }
                    const DenseParams prm{uint32_t(sh.rows), uint32_t(sh.cols), uint32_t(n), uint32_t(s_rows), uint32_t(s_cols)};
                    std::vector<double> ms(ks.size());
                    bool same = true;
                    for (size_t ki = 0; ki < ks.size(); ++ki) {
                        const K& k = ks[ki];
                        id<MTLComputePipelineState> P = pso(k.name.c_str());
                        const uint32_t rpg = k.nsg * k.R;
                        const MTLSize grid = MTLSizeMake((prm.rows + rpg - 1) / rpg, (n + k.tile - 1) / k.tile, 1);
                        std::vector<double> t;
                        for (int rep = 0; rep < 7; ++rep) {
                            std::memset(Y.contents, 0xAB, ybytes);
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                            [e setComputePipelineState:P];
                            for (int i = 0; i < pool; ++i) {
                                [e setBuffer:Ws[size_t(i)] offset:0 atIndex:0];
                                [e setBuffer:S offset:0 atIndex:1];
                                [e setBuffer:X offset:0 atIndex:2];
                                [e setBuffer:(ki == 0 ? Yref : Y) offset:0 atIndex:3];
                                [e setBytes:&prm length:sizeof prm atIndex:4];
                                [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(32 * k.nsg, 1, 1)];
                            }
                            [e endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                            if (rep > 0) t.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3 / pool);
                        }
                        ms[ki] = med(t);
                        if (ki >= 1 && std::memcmp(Y.contents, Yref.contents, size_t(n) * size_t(sh.rows) * 4) != 0) same = false;
                    }
                    const double gb = double(wbytes) / 1e6;
                    std::printf("%-4s %4dx%-4d n=%d | plain %.4f (%3.0f GB/s) tiled %.4f |", dt, sh.rows, sh.cols, n, ms[0], gb / ms[0], ms[1]);
                    size_t best = 2;
                    for (size_t ki = 2; ki < ks.size(); ++ki) {
                        std::printf(" %s %.4f", ks[ki].label.c_str(), ms[ki]);
                        if (ms[ki] < ms[best]) best = ki;
                    }
                    std::printf(" | best %s %3.0f GB/s, %.2fx plain-n1 | bitwise %s\n", ks[best].label.c_str(), gb / ms[best],
                                ms[best] / (ms[0] / n), same ? "yes" : "NO");
                    std::fflush(stdout);
                }
            }
        }
    }
    return 0;
}
