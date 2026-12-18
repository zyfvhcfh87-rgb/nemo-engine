// Prefill dense-matmul probe (prefill-mma round, REPORT-prefill-mma.md). No model, no weights:
// synthetic int8 [R, K] matrices (per-(row, 128) f32 scales) in a pool larger than the GPU
// caches, each multiplied once per pass by an X [n, K] (n = one prefill chunk), as a prefill
// chunk streams the model's projections.
//
//   clang++ -std=c++17 -O2 -fobjc-arc tools/mma_probe.mm -framework Foundation -framework Metal -o build/mma_probe
//   build/mma_probe [repo root] [kernel-file]
//
// Kernels: base = dense_matvec_i8_wide_t8 (backend_kernels.metal, the current prefill route);
// the rest from tools/mma_probe.metal (or the given file). Reports median GPU ms per matrix,
// effective TFLOPS, and rel-L2 / max-abs vs base.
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
        const std::string kfile = argc > 2 ? argv[2] : root + "/tools/mma_probe.metal";
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        std::printf("device %s, Metal4 family %d, Apple10 %d\n", dev.name.UTF8String, int([dev supportsFamily:MTLGPUFamilyMetal4]),
                    int([dev supportsFamily:MTLGPUFamilyApple10]));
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
        id<MTLLibrary> mma = compile(slurp(kfile), true);
        auto pso = [&](id<MTLLibrary> lib, const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) return nil;
            NSError* e2 = nil;
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e2];
            if (!p) std::fprintf(stderr, "pso %s: %s\n", name, e2.localizedDescription.UTF8String);
            return p;
        };
        struct K { const char* name; uint32_t TM, TN, threads; bool is_base; };
        std::vector<K> ks = {{"dense_matvec_i8_wide_t8", 8, 8, 256, true}, {"sgm_f32", 64, 64, 128, false},
                             {"sgm_f16", 64, 64, 128, false},          {"sgm_f16_k64", 64, 64, 128, false},
                             {"mpp_h_64x64_k32", 64, 64, 128, false},  {"mpp_h_64x64_k64", 64, 64, 128, false},
                             {"mpp_h_64x128_k32", 64, 128, 128, false}, {"mpp_h_64x32_k64", 64, 32, 128, false},
                             {"mpp_h_64x64_k128", 64, 64, 128, false}, {"mpp_i8dev_64x64", 64, 64, 128, false},
                             {"mpp_i8dev_64x128", 64, 128, 128, false}};
        if (argc > 3) {   // optional filter: names containing argv[3]
            std::vector<K> f;
            for (const K& k : ks)
                if (k.is_base || std::strstr(k.name, argv[3])) f.push_back(k);
            ks = f;
        }
        std::vector<id<MTLComputePipelineState>> P;
        for (const K& k : ks) P.push_back(pso(k.is_base ? base : mma, k.name));
        std::mt19937 rng(7);
        struct Shape { int rows, cols; };
        const Shape shapes[] = {{9216, 3072}, {3072, 3072}, {3072, 1536}, {1536, 3072}, {768, 3072}, {3072, 12288}};
        const int ns[] = {64, 512, 37};
        for (const Shape& sh : shapes) {
            const int R = sh.rows, C = sh.cols;
            const size_t wbytes = size_t(R) * size_t(C);
            const int pool = int(std::max<size_t>(3, (512ull << 20) / wbytes));
            std::vector<id<MTLBuffer>> Ws;
            std::normal_distribution<float> nd(0.f, 1.f);
            for (int i = 0; i < pool; ++i) {
                id<MTLBuffer> b = [dev newBufferWithLength:wbytes options:MTLResourceStorageModeShared];
                int8_t* w = (int8_t*)b.contents;
                for (size_t j = 0; j < wbytes; ++j) w[j] = int8_t(std::clamp(int(std::lround(nd(rng) * 40.f)), -127, 127));
                Ws.push_back(b);
            }
            const int s_cols = C / 128;
            id<MTLBuffer> S = [dev newBufferWithLength:size_t(R) * size_t(s_cols) * 4 options:MTLResourceStorageModeShared];
            for (int j = 0; j < R * s_cols; ++j) ((float*)S.contents)[j] = 1e-3f * (1.f + float(rng() % 1000) / 1000.f);
            const int nmax = 512;
            id<MTLBuffer> X = [dev newBufferWithLength:size_t(nmax) * size_t(C) * 4 options:MTLResourceStorageModeShared];
            for (int j = 0; j < nmax * C; ++j) ((float*)X.contents)[j] = nd(rng);
            const size_t ybytes = size_t(nmax) * size_t(R) * 4;
            id<MTLBuffer> Yref = [dev newBufferWithLength:ybytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> Y = [dev newBufferWithLength:ybytes options:MTLResourceStorageModeShared];
            for (int n : ns) {
                const DenseParams prm{uint32_t(R), uint32_t(C), uint32_t(n), uint32_t(R), uint32_t(s_cols)};
                std::printf("i8 %5dx%-5d n=%3d |", R, C, n);
                double base_ms = 0;
                for (size_t ki = 0; ki < ks.size(); ++ki) {
                    if (!P[ki]) { std::printf(" %s: n/a |", ks[ki].name); continue; }
                    const K& k = ks[ki];
                    const MTLSize grid = k.is_base ? MTLSizeMake((R + 7) / 8, (n + 7) / 8, 1)
                                                   : MTLSizeMake((R + k.TN - 1) / k.TN, (n + k.TM - 1) / k.TM, 1);
                    std::vector<double> t;
                    for (int rep = 0; rep < 5; ++rep) {
                        std::memset(Y.contents, 0, ybytes);
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        [e setComputePipelineState:P[ki]];
                        for (int i = 0; i < pool; ++i) {
                            [e setBuffer:Ws[size_t(i)] offset:0 atIndex:0];
                            [e setBuffer:S offset:0 atIndex:1];
                            [e setBuffer:X offset:0 atIndex:2];
                            [e setBuffer:(k.is_base ? Yref : Y) offset:0 atIndex:3];
                            [e setBytes:&prm length:sizeof prm atIndex:4];
                            [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(k.threads, 1, 1)];
                        }
                        [e endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (cb.status != MTLCommandBufferStatusCompleted) { std::printf(" %s FAILED |", k.name); break; }
                        if (rep > 0) t.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3 / pool);
                    }
                    const double ms = t.empty() ? 0 : med(t);
                    if (k.is_base) {
                        base_ms = ms;
                        std::printf(" base %.3f ms |", ms);
                        continue;
                    }
                    double d2 = 0, r2 = 0, mx = 0;
                    const float* a = (const float*)Y.contents;
                    const float* b = (const float*)Yref.contents;
                    for (size_t j = 0; j < size_t(n) * size_t(R); ++j) {
                        const double d = double(a[j]) - double(b[j]);
                        d2 += d * d;
                        r2 += double(b[j]) * double(b[j]);
                        mx = std::max(mx, std::fabs(d));
                    }
                    const double tf = 2.0 * n * double(R) * C / (ms * 1e-3) / 1e12;
                    std::printf(" %s %.3f (%.1fx, %.1f TF, rel %.1e) |", k.name, ms, base_ms / ms, tf, std::sqrt(d2 / std::max(r2, 1e-30)));
                }
                std::printf("\n");
                std::fflush(stdout);
            }
        }
    }
    return 0;
}
