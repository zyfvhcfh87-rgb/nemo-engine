// Metal round-trip probe (batching round, REPORT-batching.md section 1): separates the
// per-command-buffer round trip (commit + waitUntilCompleted) from GPU execution time.
// No model, no weights: one 64x64 fp32 matvec kernel compiled inline.
//
//   clang++ -std=c++17 -O2 -fobjc-arc tools/metal_rt_probe.mm -framework Foundation -framework Metal -o build/metal_rt_probe
//   build/metal_rt_probe
//
// Prints medians of: empty command buffer round trip; one dispatch per command buffer
// (wall vs GPUEndTime-GPUStartTime); N dispatches in one command buffer (wall / N);
// whether stage-boundary timestamp counters are available (per-encoder GPU timing).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

static const char* kSrc = R"(
#include <metal_stdlib>
using namespace metal;
kernel void mv(device const float* W [[buffer(0)]], device const float* x [[buffer(1)]], device float* y [[buffer(2)]],
               constant uint& n [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float acc = 0.0f;
    for (uint c = lane; c < n; c += 32) acc = fma(W[tg * n + c], x[c], acc);
    acc = simd_sum(acc);
    if (lane == 0) y[tg] = acc;
}
)";

static double med(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { std::fprintf(stderr, "no Metal device\n"); return 1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(kSrc) options:[MTLCompileOptions new] error:&err];
        id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mv"] error:&err];
        const uint32_t n = 64;
        id<MTLBuffer> W = [dev newBufferWithLength:n * n * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> x = [dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> y = [dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
        using C = std::chrono::steady_clock;
        auto encode = [&](id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:ps];
            [e setBuffer:W offset:0 atIndex:0];
            [e setBuffer:x offset:0 atIndex:1];
            [e setBuffer:y offset:0 atIndex:2];
            [e setBytes:&n length:4 atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        };
        std::printf("device: %s\n", dev.name.UTF8String);
        for (int warm = 0; warm < 50; ++warm) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            [cb commit];
            [cb waitUntilCompleted];
        }
        std::vector<double> rt, wall1, gpu1;
        for (int i = 0; i < 300; ++i) {
            const auto t0 = C::now();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            [cb commit];
            [cb waitUntilCompleted];
            rt.push_back(std::chrono::duration<double, std::micro>(C::now() - t0).count());
        }
        for (int i = 0; i < 300; ++i) {
            const auto t0 = C::now();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            encode(e);
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            wall1.push_back(std::chrono::duration<double, std::micro>(C::now() - t0).count());
            gpu1.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6);
        }
        std::printf("empty command buffer, commit+wait:       median %7.1f us\n", med(rt));
        std::printf("1 dispatch per command buffer, wall:     median %7.1f us   GPU time %6.1f us\n", med(wall1), med(gpu1));
        for (int N : {10, 100, 500}) {
            std::vector<double> w, g;
            for (int r = 0; r < 30; ++r) {
                const auto t0 = C::now();
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
                for (int i = 0; i < N; ++i) encode(e);
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                w.push_back(std::chrono::duration<double, std::micro>(C::now() - t0).count() / N);
                g.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / N);
            }
            std::printf("%3d dispatches in 1 command buffer:      wall %6.2f us/dispatch, GPU %6.2f us/dispatch\n", N, med(w), med(g));
        }
        std::printf("stage-boundary counter sampling: %s; dispatch-boundary: %s\n",
                    [dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary] ? "yes" : "no",
                    [dev supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary] ? "yes" : "no");
        for (id<MTLCounterSet> cs in dev.counterSets) std::printf("counter set: %s\n", cs.name.UTF8String);
    }
    return 0;
}
