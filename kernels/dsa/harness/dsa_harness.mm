// Plan-driven multi-dispatch Metal harness for the DSA kernels (synthetic data only).
//
// usage: dsa_harness <plan.json>
//
// plan.json:
//   { "lib": "dsa_kernels.metal" | "x.metallib",
//     "buffers": [ {"in": PATH} | {"out": PATH, "nbytes": N} | {"io": [IN, OUT]}
//                 | {"scratch": NBYTES} ],
//     "steps":   [ {"kernel": NAME, "grid": [X,Y,Z], "tg": [X,Y,Z],
//                   "bind": [buffer indices...], "params": PATH} ],   // params -> setBytes
//                                                                     //   at index len(bind)
//     "iters": I }                                                    // 0 = correctness only
//
// All steps run in order in ONE command buffer / encoder with a buffer memory barrier
// between dispatches. Outputs (out/io) are written after that first run. With iters > 0
// the whole plan and every step on its own are timed (GPUEndTime - GPUStartTime, median
// over iters after 10 warm-up runs); one JSON line goes to stdout. io buffers keep
// evolving during timing; only the first run's results are written.
// .metal sources are compiled at runtime (newLibraryWithSource, MTLMathModeSafe).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static void die(const std::string& msg, NSError* err = nil) {
    fprintf(stderr, "error: %s%s%s\n", msg.c_str(), err ? ": " : "",
            err ? err.localizedDescription.UTF8String : "");
    exit(1);
}

struct Buf { std::string out; size_t nbytes = 0; id<MTLBuffer> mtl; };
struct Step {
    std::string kernel;
    MTLSize grid, tg;
    std::vector<int> bind;
    NSData* params = nil;
    id<MTLComputePipelineState> pso;
};

static MTLSize size3(NSArray* a) {
    if (![a isKindOfClass:[NSArray class]] || a.count != 3) die("grid/tg must be [x,y,z]");
    return MTLSizeMake([a[0] unsignedLongValue], [a[1] unsignedLongValue], [a[2] unsignedLongValue]);
}

int main(int argc, const char** argv) {
    @autoreleasepool {
        if (argc != 2) die("usage: dsa_harness plan.json");
        NSError* err = nil;
        NSData* pj = [NSData dataWithContentsOfFile:@(argv[1])];
        if (!pj) die("cannot read plan");
        NSDictionary* plan = [NSJSONSerialization JSONObjectWithData:pj options:0 error:&err];
        if (!plan) die("bad plan json", err);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) die("no Metal device");
        NSString* libPath = plan[@"lib"];
        const bool precompiled = [libPath hasSuffix:@".metallib"];
        id<MTLLibrary> lib = nil;
        if (precompiled) {
            lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:libPath] error:&err];
        } else {
            NSString* src = [NSString stringWithContentsOfFile:libPath encoding:NSUTF8StringEncoding
                                                         error:&err];
            if (!src) die("cannot read metal source", err);
            MTLCompileOptions* opts = [MTLCompileOptions new];
            opts.mathMode = MTLMathModeSafe;
            lib = [dev newLibraryWithSource:src options:opts error:&err];
        }
        if (!lib) die("library load/compile failed", err);

        const MTLResourceOptions ro = MTLResourceStorageModeShared;
        std::vector<Buf> bufs;
        for (NSDictionary* b in plan[@"buffers"]) {
            Buf B;
            NSString* inPath = b[@"in"];
            if (b[@"io"]) { inPath = b[@"io"][0]; B.out = [b[@"io"][1] UTF8String]; }
            if (inPath) {
                NSData* d = [NSData dataWithContentsOfFile:inPath];
                if (!d) die(std::string("cannot read ") + inPath.UTF8String);
                B.nbytes = d.length;
                B.mtl = [dev newBufferWithBytes:d.bytes length:std::max<size_t>(d.length, 16) options:ro];
            } else {
                B.nbytes = [(b[@"out"] ? b[@"nbytes"] : b[@"scratch"]) unsignedLongLongValue];
                if (b[@"out"]) B.out = [b[@"out"] UTF8String];
                B.mtl = [dev newBufferWithLength:std::max<size_t>(B.nbytes, 16) options:ro];
                memset(B.mtl.contents, 0xFF, B.nbytes);  // poison: unwritten -> NaN / -1
            }
            bufs.push_back(B);
        }

        std::map<std::string, id<MTLComputePipelineState>> psos;
        std::vector<Step> steps;
        for (NSDictionary* s in plan[@"steps"]) {
            Step S;
            S.kernel = [s[@"kernel"] UTF8String];
            S.grid = size3(s[@"grid"]);
            S.tg = size3(s[@"tg"]);
            for (NSNumber* i in s[@"bind"]) {
                if (i.intValue < 0 || (size_t)i.intValue >= bufs.size()) die("bad bind index");
                S.bind.push_back(i.intValue);
            }
            if (s[@"params"]) {
                S.params = [NSData dataWithContentsOfFile:s[@"params"]];
                if (!S.params) die("cannot read params");
            }
            auto it = psos.find(S.kernel);
            if (it == psos.end()) {
                id<MTLFunction> fn = [lib newFunctionWithName:@(S.kernel.c_str())];
                if (!fn) die("kernel not found: " + S.kernel);
                id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
                if (!p) die("pipeline creation failed: " + S.kernel, err);
                if (p.threadExecutionWidth != 32) die("kernels assume 32-wide SIMD-groups");
                it = psos.emplace(S.kernel, p).first;
            }
            S.pso = it->second;
            if (S.tg.width * S.tg.height * S.tg.depth > S.pso.maxTotalThreadsPerThreadgroup)
                die("threadgroup too large for " + S.kernel);
            steps.push_back(S);
        }

        id<MTLCommandQueue> q = [dev newCommandQueue];
        auto run = [&](int first, int last, int reps = 1) -> double {   // steps [first, last)
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int r = 0; r < reps; ++r)
                for (int k = first; k < last; ++k) {
                    const Step& S = steps[k];
                    [enc setComputePipelineState:S.pso];
                    for (size_t i = 0; i < S.bind.size(); ++i)
                        [enc setBuffer:bufs[S.bind[i]].mtl offset:0 atIndex:i];
                    if (S.params) [enc setBytes:S.params.bytes length:S.params.length atIndex:S.bind.size()];
                    [enc dispatchThreadgroups:S.grid threadsPerThreadgroup:S.tg];
                    if (k + 1 < last || r + 1 < reps) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) die("command buffer failed", cb.error);
            return (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
        };

        const int n = (int)steps.size();
        run(0, n);
        for (auto& b : bufs)
            if (!b.out.empty() &&
                ![[NSData dataWithBytes:b.mtl.contents length:b.nbytes] writeToFile:@(b.out.c_str())
                                                                         atomically:NO])
                die("cannot write " + b.out);
        const int iters = [plan[@"iters"] intValue];
        if (iters <= 0) { printf("{\"ok\":true}\n"); return 0; }

        auto median = [&](int first, int last, double* mn) {
            for (int i = 0; i < 10; ++i) run(first, last);   // warm-up (GPU clock ramp)
            std::vector<double> t;
            for (int i = 0; i < iters; ++i) t.push_back(run(first, last));
            std::sort(t.begin(), t.end());
            *mn = t.front();
            return t[t.size() / 2];
        };
        double mn;
        const double planMed = median(0, n, &mn);
        const double planMin = mn;
        // steady state: the whole plan `iters` times back-to-back in one command buffer
        const double planBatched = run(0, n, iters) / iters;
        printf("{\"device\":\"%s\",\"compile\":\"%s\",\"iters\":%d,\"plan_median_us\":%.3f,"
               "\"plan_min_us\":%.3f,\"plan_batched_us\":%.3f,\"steps\":[",
               dev.name.UTF8String, precompiled ? "metallib" : "runtime-source", iters, planMed,
               planMin, planBatched);
        for (int k = 0; k < n; ++k) {
            const double med = n == 1 ? planMed : median(k, k + 1, &mn);
            const double bat = n == 1 ? planBatched : run(k, k + 1, iters) / iters;
            printf("%s{\"kernel\":\"%s\",\"median_us\":%.3f,\"min_us\":%.3f,\"batched_us\":%.3f}",
                   k ? "," : "", steps[k].kernel.c_str(), med, mn, bat);
        }
        printf("]}\n");
    }
    return 0;
}
