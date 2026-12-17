// Minimal Metal harness for the MXFP4 matvec kernel.
//
// usage: mxfp4_harness <kernels.metal|kernels.metallib> <kernel_name> <N> <K>
//                      <packed.bin> <scales.bin> <x.bin> <y_out.bin>
//                      [--iters I] [--rows-per-tg S] [-D NAME=VALUE]...
//
// Reads raw little-endian buffers produced by test_mxfp4.py (synthetic data
// only), runs the kernel once for correctness, writes y (fp32 [N]) to
// y_out.bin, then times I dispatches and prints one JSON line on stdout.
//
// A .metal path is compiled at runtime (newLibraryWithSource); -D macros are
// only honoured in that mode. A .metallib path is loaded as a precompiled
// library (from `xcrun -sdk macosx metal`), which needs the Metal Toolchain.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

struct MatvecParams { uint32_t N; uint32_t K; };

static void die(const char* msg, NSError* err = nil) {
    fprintf(stderr, "error: %s%s%s\n", msg, err ? ": " : "",
            err ? err.localizedDescription.UTF8String : "");
    exit(1);
}

static NSData* readFile(const char* path, size_t expect) {
    NSData* d = [NSData dataWithContentsOfFile:@(path)];
    if (!d) die((std::string("cannot read ") + path).c_str());
    if (d.length != expect) {
        fprintf(stderr, "error: %s has %zu bytes, expected %zu\n", path, (size_t)d.length, expect);
        exit(1);
    }
    return d;
}

int main(int argc, const char** argv) {
    @autoreleasepool {
        if (argc < 9) {
            fprintf(stderr, "usage: %s lib kernel N K packed scales x y_out [--iters I] "
                            "[--rows-per-tg S] [-D NAME=VAL]...\n", argv[0]);
            return 2;
        }
        const char* libPath = argv[1];
        const char* kname = argv[2];
        const uint32_t N = (uint32_t)strtoul(argv[3], nullptr, 10);
        const uint32_t K = (uint32_t)strtoul(argv[4], nullptr, 10);
        int iters = 200, rowsPerTG = 4;
        NSMutableDictionary<NSString*, NSObject*>* macros = [NSMutableDictionary dictionary];
        for (int i = 9; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--iters" && i + 1 < argc) iters = atoi(argv[++i]);
            else if (a == "--rows-per-tg" && i + 1 < argc) rowsPerTG = atoi(argv[++i]);
            else if (a == "-D" && i + 1 < argc) {
                std::string kv = argv[++i];
                size_t eq = kv.find('=');
                NSString* k = @(kv.substr(0, eq).c_str());
                macros[k] = eq == std::string::npos ? @1 : @(atoi(kv.substr(eq + 1).c_str()));
            } else die(("unknown arg " + a).c_str());
        }
        if (K % 32 != 0) die("K must be a multiple of 32");

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) die("no Metal device");

        NSError* err = nil;
        id<MTLLibrary> lib = nil;
        std::string lp = libPath;
        const bool precompiled = lp.size() > 9 && lp.substr(lp.size() - 9) == ".metallib";
        if (precompiled) {
            if (macros.count) die("-D is only supported when compiling .metal source");
            lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(libPath)] error:&err];
        } else {
            NSString* src = [NSString stringWithContentsOfFile:@(libPath)
                                                      encoding:NSUTF8StringEncoding error:&err];
            if (!src) die("cannot read metal source", err);
            MTLCompileOptions* opts = [MTLCompileOptions new];
            opts.preprocessorMacros = macros;
            opts.mathMode = MTLMathModeSafe;  // keep IEEE semantics (NaN scales) for v1
            lib = [dev newLibraryWithSource:src options:opts error:&err];
        }
        if (!lib) die("library load/compile failed", err);
        id<MTLFunction> fn = [lib newFunctionWithName:@(kname)];
        if (!fn) die("kernel not found in library");
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) die("pipeline creation failed", err);
        if (pso.threadExecutionWidth != 32) die("kernel assumes 32-wide SIMD-groups");
        if ((NSUInteger)(32 * rowsPerTG) > pso.maxTotalThreadsPerThreadgroup)
            die("rows-per-tg too large for this pipeline");

        // x element size is inferred from the file length (fp32 or bf16).
        NSData* xd = [NSData dataWithContentsOfFile:@(argv[7])];
        if (!xd || (xd.length != (size_t)K * 4 && xd.length != (size_t)K * 2))
            die("x.bin must hold K fp32 or K bf16 values");
        NSData* wd = readFile(argv[5], (size_t)N * K / 2);
        NSData* sd = readFile(argv[6], (size_t)N * K / 32);

        const MTLResourceOptions ro = MTLResourceStorageModeShared;
        id<MTLBuffer> bw = [dev newBufferWithBytes:wd.bytes length:wd.length options:ro];
        id<MTLBuffer> bs = [dev newBufferWithBytes:sd.bytes length:sd.length options:ro];
        id<MTLBuffer> bx = [dev newBufferWithBytes:xd.bytes length:xd.length options:ro];
        id<MTLBuffer> by = [dev newBufferWithLength:(size_t)N * 4 options:ro];
        memset(by.contents, 0xFF, (size_t)N * 4);  // poison: catches unwritten rows (NaN)
        MatvecParams prm{N, K};

        id<MTLCommandQueue> q = [dev newCommandQueue];
        const MTLSize tg = MTLSizeMake(32 * rowsPerTG, 1, 1);
        const MTLSize grid = MTLSizeMake((N + rowsPerTG - 1) / rowsPerTG, 1, 1);
        auto encode = [&](id<MTLCommandBuffer> cb, int n) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bw offset:0 atIndex:0];
            [enc setBuffer:bs offset:0 atIndex:1];
            [enc setBuffer:bx offset:0 atIndex:2];
            [enc setBuffer:by offset:0 atIndex:3];
            [enc setBytes:&prm length:sizeof(prm) atIndex:4];
            for (int i = 0; i < n; ++i)
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [enc endEncoding];
        };
        auto runOnce = [&](int n) -> double {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            encode(cb, n);
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) die("command buffer failed", cb.error);
            return (cb.GPUEndTime - cb.GPUStartTime) * 1e6;  // microseconds
        };

        // Correctness run, then write y before timing.
        runOnce(1);
        if (![[NSData dataWithBytes:by.contents length:(size_t)N * 4]
                writeToFile:@(argv[8]) atomically:YES])
            die("cannot write y_out");

        // Timing: per-dispatch command buffers (includes cb overhead) and one
        // command buffer with `iters` back-to-back dispatches (amortized).
        for (int i = 0; i < 50; ++i) runOnce(1);  // warm-up (GPU clock ramp)
        std::vector<double> t;
        for (int i = 0; i < iters; ++i) t.push_back(runOnce(1));
        std::sort(t.begin(), t.end());
        const double batched = runOnce(iters) / iters;
        const double bytes = (double)N * K / 2 + (double)N * K / 32 + xd.length + (double)N * 4;

        printf("{\"kernel\":\"%s\",\"N\":%u,\"K\":%u,\"rows_per_tg\":%d,\"iters\":%d,"
               "\"compile\":\"%s\",\"device\":\"%s\",\"cb_median_us\":%.3f,\"cb_min_us\":%.3f,"
               "\"batched_avg_us\":%.3f,\"bytes\":%.0f,\"batched_GBps\":%.1f}\n",
               kname, N, K, rowsPerTG, iters, precompiled ? "metallib" : "runtime-source",
               dev.name.UTF8String, t[t.size() / 2], t.front(), batched, bytes,
               bytes / (batched * 1e-6) / 1e9);
    }
    return 0;
}
