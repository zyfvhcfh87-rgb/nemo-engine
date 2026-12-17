// Generic single-kernel Metal harness for the GDP kernels (synthetic data only).
//
// usage: gdp_harness <kernels.metal|.metallib> <kernel_name>
//          --grid X Y Z --tg X Y Z            threadgroups per grid, threads per threadgroup
//          [--in PATH] [--out PATH NBYTES] [--io INPATH OUTPATH]...   buffers, bound at
//                                             indices 0..n-1 in command-line order
//          [--params PATH]                    raw bytes -> setBytes at index n
//          [--iters I]                        timing iterations (0 = correctness only)
//
// Runs the kernel once, writes every --out/--io buffer, then (iters > 0) times the
// dispatch and prints one JSON line on stdout. --io buffers keep evolving during
// timing (state update in place); only the first run's results are written.
// A .metal path is compiled at runtime (newLibraryWithSource, MTLMathModeSafe).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void die(const std::string& msg, NSError* err = nil) {
    fprintf(stderr, "error: %s%s%s\n", msg.c_str(), err ? ": " : "",
            err ? err.localizedDescription.UTF8String : "");
    exit(1);
}

struct Buf {
    std::string in, out;
    size_t nbytes = 0;
    id<MTLBuffer> mtl;
};

int main(int argc, const char** argv) {
    @autoreleasepool {
        if (argc < 3) die("usage: gdp_harness lib kernel --grid X Y Z --tg X Y Z [buffers...]");
        const std::string libPath = argv[1];
        const char* kname = argv[2];
        MTLSize grid = MTLSizeMake(1, 1, 1), tg = MTLSizeMake(1, 1, 1);
        std::vector<Buf> bufs;
        std::string paramsPath;
        int iters = 0;
        for (int i = 3; i < argc; ++i) {
            std::string a = argv[i];
            auto need = [&](int n) { if (i + n >= argc) die("missing value for " + a); };
            if (a == "--grid" || a == "--tg") {
                need(3);
                MTLSize s = MTLSizeMake(strtoul(argv[i + 1], 0, 10), strtoul(argv[i + 2], 0, 10),
                                        strtoul(argv[i + 3], 0, 10));
                (a == "--grid" ? grid : tg) = s;
                i += 3;
            } else if (a == "--in") { need(1); Buf b; b.in = argv[++i]; bufs.push_back(b); }
            else if (a == "--out") {
                need(2); Buf b; b.out = argv[++i]; b.nbytes = strtoull(argv[++i], 0, 10);
                bufs.push_back(b);
            } else if (a == "--io") {
                need(2); Buf b; b.in = argv[++i]; b.out = argv[++i]; bufs.push_back(b);
            } else if (a == "--params") { need(1); paramsPath = argv[++i]; }
            else if (a == "--iters") { need(1); iters = atoi(argv[++i]); }
            else die("unknown arg " + a);
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) die("no Metal device");
        NSError* err = nil;
        id<MTLLibrary> lib = nil;
        const bool precompiled = libPath.size() > 9 && libPath.substr(libPath.size() - 9) == ".metallib";
        if (precompiled) {
            lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(libPath.c_str())] error:&err];
        } else {
            NSString* src = [NSString stringWithContentsOfFile:@(libPath.c_str())
                                                      encoding:NSUTF8StringEncoding error:&err];
            if (!src) die("cannot read metal source", err);
            MTLCompileOptions* opts = [MTLCompileOptions new];
            opts.mathMode = MTLMathModeSafe;
            lib = [dev newLibraryWithSource:src options:opts error:&err];
        }
        if (!lib) die("library load/compile failed", err);
        id<MTLFunction> fn = [lib newFunctionWithName:@(kname)];
        if (!fn) die(std::string("kernel not found: ") + kname);
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) die("pipeline creation failed", err);
        if (pso.threadExecutionWidth != 32) die("kernels assume 32-wide SIMD-groups");
        if (tg.width * tg.height * tg.depth > pso.maxTotalThreadsPerThreadgroup)
            die("threadgroup too large for this pipeline");

        const MTLResourceOptions ro = MTLResourceStorageModeShared;
        double bytesMoved = 0;
        for (auto& b : bufs) {
            if (!b.in.empty()) {
                NSData* d = [NSData dataWithContentsOfFile:@(b.in.c_str())];
                if (!d) die("cannot read " + b.in);
                b.nbytes = d.length;
                b.mtl = [dev newBufferWithBytes:d.bytes length:std::max<size_t>(d.length, 4) options:ro];
            } else {
                b.mtl = [dev newBufferWithLength:std::max<size_t>(b.nbytes, 4) options:ro];
                memset(b.mtl.contents, 0xFF, b.nbytes);  // poison: unwritten -> NaN
            }
            bytesMoved += b.nbytes * (!b.in.empty() && !b.out.empty() ? 2 : 1);
        }
        NSData* prm = nil;
        if (!paramsPath.empty()) {
            prm = [NSData dataWithContentsOfFile:@(paramsPath.c_str())];
            if (!prm) die("cannot read params " + paramsPath);
        }

        id<MTLCommandQueue> q = [dev newCommandQueue];
        auto runOnce = [&](int n) -> double {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            for (size_t i = 0; i < bufs.size(); ++i) [enc setBuffer:bufs[i].mtl offset:0 atIndex:i];
            if (prm) [enc setBytes:prm.bytes length:prm.length atIndex:bufs.size()];
            for (int i = 0; i < n; ++i) {
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                if (i + 1 < n) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) die("command buffer failed", cb.error);
            return (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
        };

        runOnce(1);
        for (auto& b : bufs)
            if (!b.out.empty() &&
                ![[NSData dataWithBytes:b.mtl.contents length:b.nbytes] writeToFile:@(b.out.c_str())
                                                                         atomically:YES])
                die("cannot write " + b.out);
        if (iters <= 0) { printf("{\"kernel\":\"%s\"}\n", kname); return 0; }

        for (int i = 0; i < 20; ++i) runOnce(1);  // warm-up (GPU clock ramp)
        std::vector<double> t;
        for (int i = 0; i < iters; ++i) t.push_back(runOnce(1));
        std::sort(t.begin(), t.end());
        const double batched = runOnce(iters) / iters;
        printf("{\"kernel\":\"%s\",\"iters\":%d,\"compile\":\"%s\",\"device\":\"%s\","
               "\"cb_median_us\":%.3f,\"cb_min_us\":%.3f,\"batched_avg_us\":%.3f,"
               "\"bytes\":%.0f,\"batched_GBps\":%.2f}\n",
               kname, iters, precompiled ? "metallib" : "runtime-source", dev.name.UTF8String,
               t[t.size() / 2], t.front(), batched, bytesMoved,
               bytesMoved / (batched * 1e-6) / 1e9);
    }
    return 0;
}
