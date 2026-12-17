// MetalBackend: dispatches the verified kernels behind the Backend seam (backend.hpp).
//
// Kernel sources are compiled at construction from <source_root>/kernels/... with
// MTLMathModeSafe (same as the kernel harnesses that verified them):
//   kernels/gdp/gdp_kernels.metal       gdp_conv_silu, gdp_gates, gdp_recurrence_f32_c{1,2,4}, gdp_out_gate
//   kernels/dsa/dsa_kernels.metal       dsa_kv_append, dsa_indexer_k_append, dsa_indexer_scores_q{1,8},
//                                       dsa_topk, dsa_sparse_mqa_mma
//   kernels/mxfp4/mxfp4_kernels.metal   mxfp4_matvec_f32
//   kernels/backend/backend_kernels.metal  dense_matvec_{bf16,f32,fp8}, ffn_act
//
// Memory (unified): register_region() wraps page-aligned host regions (weight mmap, KV /
// indexer planes, GDP state store, expert arena) in no-copy MTLBuffers. An op argument
// inside a region is bound at its byte offset -- the kernels read weights and write KV
// rows / recurrent state in place. Other pointers are staged through a bump-allocated
// shared scratch buffer (inputs copied in, outputs copied back after the wait).
//
// Every op = one command buffer (serial compute encoder: dispatches see each other's
// writes in order), committed and waited on. Synchronous by design (correctness-first
// integration; fusing ops / keeping activations resident is an open item).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/backend.hpp"

#ifndef NEMO_SOURCE_ROOT
#define NEMO_SOURCE_ROOT ""
#endif

namespace nemo {
namespace {

// Parameter blocks: byte-identical to the kernels' structs.
struct DenseParams { uint32_t rows, cols, n, s_rows, s_cols; };
struct ActParams { uint32_t n; float c; };
struct ConvParams { uint32_t T, C; };
struct GateParams { uint32_t T, H, NH, neg_eig, has_lb; float lb; };
struct RecParams { uint32_t T, H, NH, DV, l2norm; float scale, eps; };
struct OutParams { uint32_t T, D, G, norm_before_gate; float eps; };
struct KVAppendParams { uint32_t T, pos0; float amax_floor; };
struct IKAppendParams { uint32_t T, pos0; float eps, amax_floor; uint32_t bf16, norm; };
struct ScoreParams { uint32_t C, pos0, nkeys, ld; float weights_scale, q_amax_floor; };
struct TopkParams { uint32_t C, pos0, ld, K; };
struct MQAParams { uint32_t T, pos0, K, nsplit, dense; float sm_scale_log2; };
struct MatvecParams { uint32_t N, K; };

[[noreturn]] void fail(const std::string& m, NSError* e = nil) {
    throw std::runtime_error("metal backend: " + m + (e ? std::string(": ") + e.localizedDescription.UTF8String : ""));
}

uint32_t u32(int64_t v) {
    if (v < 0 || v > int64_t(UINT32_MAX)) fail("dimension out of uint32 range");
    return uint32_t(v);
}

class MetalBackend final : public Backend {
public:
    explicit MetalBackend(const BackendOptions& o) : opt_(o) {
        @autoreleasepool {
            dev_ = MTLCreateSystemDefaultDevice();
            if (!dev_) fail("no Metal device");
            q_ = [dev_ newCommandQueue];
            page_ = size_t(getpagesize());
            std::string root = o.source_root;
            if (root.empty()) root = NEMO_SOURCE_ROOT;
            if (root.empty()) {
                const char* env = std::getenv("NEMO_SOURCE_ROOT");
                if (env) root = env;
            }
            if (root.empty()) fail("no kernel source root (BackendOptions::source_root / NEMO_SOURCE_ROOT)");
            load(root + "/kernels/gdp/gdp_kernels.metal",
                 {"gdp_conv_silu", "gdp_gates", "gdp_recurrence_f32_c1", "gdp_recurrence_f32_c2", "gdp_recurrence_f32_c4",
                  "gdp_out_gate"});
            load(root + "/kernels/dsa/dsa_kernels.metal",
                 {"dsa_kv_append", "dsa_indexer_k_append", "dsa_indexer_scores_q1", "dsa_indexer_scores_q8", "dsa_topk",
                  "dsa_sparse_mqa_mma"});
            load(root + "/kernels/mxfp4/mxfp4_kernels.metal", {"mxfp4_matvec_f32"});
            load(root + "/kernels/backend/backend_kernels.metal",
                 {"dense_matvec_bf16", "dense_matvec_f32", "dense_matvec_fp8", "ffn_act"});
        }
    }

    BackendKind kind() const override { return BackendKind::Metal; }
    int expert_batch() const override { return std::max(1, opt_.expert_batch); }

    void check_dims(const ref::GdpDims& g, const ref::DsaDims& d) const override {
        if (g.DK != 128) throw std::invalid_argument("metal backend: GDP kernels are compiled for qk_head_dim 128 (GDP_DK)");
        if (g.KCONV != 4) throw std::invalid_argument("metal backend: gdp_conv_silu is a 4-tap kernel (conv_kernel_size 4)");
        if (d.HQ != 16 || d.HD != 256 || d.group != 128)
            throw std::invalid_argument("metal backend: DSA kernels are compiled for 16 query heads x head_dim 256 (scale group 128)");
        if (d.HI != 4 || d.DI != 128)
            throw std::invalid_argument("metal backend: DSA indexer kernels are compiled for 4 heads x 128");
    }

    void register_region(const void* base, size_t len) override {
        if (!base || !len) return;
        const uintptr_t b = reinterpret_cast<uintptr_t>(base);
        if (b % page_) return;                               // not wrappable: ops stage through scratch
        const size_t rl = (len + page_ - 1) / page_ * page_;
        if (rl > dev_.maxBufferLength) return;
        @autoreleasepool {
            id<MTLBuffer> buf = [dev_ newBufferWithBytesNoCopy:const_cast<void*>(base) length:rl
                                                       options:MTLResourceStorageModeShared deallocator:nil];
            if (!buf) return;
            regions_[b] = Region{b, len, buf};
        }
    }

    // ------------------------------------------------------------------ ops
    void matmul(const ref::DenseW& W, const float* X, int n, float* Y) override {
        if (n <= 0) return;
        Call c(*this);
        const size_t es = W.dt == ref::WDType::BF16 ? 2 : W.dt == ref::WDType::F32 ? 4 : 1;
        const Arg w = c.in(W.p, size_t(W.rows) * size_t(W.cols) * es);
        const Arg x = c.in(X, size_t(n) * size_t(W.cols) * 4);
        const Arg sc = W.dt == ref::WDType::F8E4M3 ? c.in(W.scale, size_t(W.s_rows) * size_t(W.s_cols) * 4) : x;
        const Arg y = c.out(Y, size_t(n) * size_t(W.rows) * 4);
        const DenseParams p{u32(W.rows), u32(W.cols), u32(n), u32(W.s_rows), u32(W.s_cols)};
        const char* k = W.dt == ref::WDType::BF16 ? "dense_matvec_bf16" : W.dt == ref::WDType::F32 ? "dense_matvec_f32" : "dense_matvec_fp8";
        c.run([&](id<MTLComputeCommandEncoder> e) {
            constexpr uint32_t NSG = 4;
            dispatch(e, k, {w, sc, x, y}, &p, sizeof p, MTLSizeMake((p.rows + NSG - 1) / NSG, p.n, 1), MTLSizeMake(32 * NSG, 1, 1));
        });
    }

    void gdp_mixer(const ref::GdpDims& d, const ref::GdpParams& gp, int n, const GdpProj& in, ref::GdpState st,
                   float* y) override {
        if (n <= 0) return;
        const size_t N = size_t(n), cq = size_t(d.cq()), ck = size_t(d.ck()), cv = size_t(d.cv()), nb = size_t(d.H * d.NH),
                     H = size_t(d.H), hv = size_t(d.H) * size_t(d.DV), K1 = size_t(d.KCONV - 1);
        Call c(*this);
        const Arg qp = c.in(in.q, N * cq * 4), kp = c.in(in.k, N * ck * 4), vp = c.in(in.v, N * cv * 4);
        const Arg bp = c.in(in.b, N * nb * 4), ap = c.in(in.a, N * H * 4), zp = c.in(in.z, N * hv * 4);
        const Arg wq = c.in(gp.q_conv.data(), cq * 16), wk = c.in(gp.k_conv.data(), ck * 16), wv = c.in(gp.v_conv.data(), cv * 16);
        const Arg alog = c.in(gp.A_log.data(), H * 4), dtb = c.in(gp.dt_bias.data(), H * 4), onw = c.in(gp.o_norm.data(), hv * 4);
        const Arg csq = c.io(st.conv_q, K1 * cq * 4), csk = c.io(st.conv_k, K1 * ck * 4), csv = c.io(st.conv_v, K1 * cv * 4);
        const Arg S = c.io(st.S, H * size_t(d.DK) * size_t(d.DV) * 4);
        const Arg qc = c.scratch(N * cq * 4), kc = c.scratch(N * ck * 4), vc = c.scratch(N * cv * 4);
        const Arg beta = c.scratch(N * nb * 4), g = c.scratch(N * H * 4), o = c.scratch(N * hv * 4);
        const Arg out = c.out(y, N * hv * 4);
        const ConvParams pq{u32(n), u32(cq)}, pk{u32(n), u32(ck)}, pv{u32(n), u32(cv)};
        const GateParams pg{u32(n), u32(d.H), u32(d.NH), 0u, gp.has_lower_bound ? 1u : 0u, gp.lower_bound};
        const int cps = d.DV % 4 == 0 ? 2 : d.DV % 2 == 0 ? 2 : 1;
        int sgs = 4;
        while (sgs > 1 && d.DV % (cps * sgs)) sgs /= 2;
        const RecParams pr{u32(n), u32(d.H), u32(d.NH), u32(d.DV), 1u, 1.f / std::sqrt(float(d.DK)), gp.l2_eps};
        const OutParams po{u32(n), u32(hv), u32(d.DV), 0u, gp.norm_eps};
        const std::string rec = "gdp_recurrence_f32_c" + std::to_string(cps);
        c.run([&](id<MTLComputeCommandEncoder> e) {
            auto conv = [&](const Arg& x, const Arg& w, const Arg& cs, const Arg& yy, const ConvParams& p) {
                dispatch(e, "gdp_conv_silu", {x, w, cs, yy}, &p, sizeof p, MTLSizeMake((p.C + 63) / 64, 1, 1), MTLSizeMake(64, 1, 1));
            };
            conv(qp, wq, csq, qc, pq);
            conv(kp, wk, csk, kc, pk);
            conv(vp, wv, csv, vc, pv);
            dispatch(e, "gdp_gates", {bp, ap, alog, dtb, beta, g}, &pg, sizeof pg,
                     MTLSizeMake((nb + H + 31) / 32, N, 1), MTLSizeMake(32, 1, 1));
            dispatch(e, rec.c_str(), {qc, kc, vc, beta, g, S, o}, &pr, sizeof pr,
                     MTLSizeMake((size_t(d.DV) + size_t(cps * sgs) - 1) / size_t(cps * sgs), H, 1), MTLSizeMake(32 * size_t(sgs), 1, 1));
            const size_t ntg = std::min<size_t>(256, size_t(d.DV));
            dispatch(e, "gdp_out_gate", {o, zp, onw, out}, &po, sizeof po, MTLSizeMake(H, N, 1), MTLSizeMake(ntg, 1, 1));
        });
    }

    void dsa_kv_append(const ref::DsaDims& d, int n, const float* k, const float* v, uint8_t* k_rows, uint8_t* v_rows,
                       size_t rb, float amax_floor) override {
        if (n <= 0) return;
        if (rb != size_t(d.kv_plane_row_bytes())) fail("KV plane row bytes != DsaDims::kv_plane_row_bytes()");
        const size_t N = size_t(n);
        Call c(*this);
        const Arg ka = c.in(k, N * size_t(d.HD) * 4), va = c.in(v, N * size_t(d.HD) * 4);
        const Arg kc = c.out(k_rows, N * rb), vc = c.out(v_rows, N * rb);
        const KVAppendParams p{u32(n), 0u, amax_floor};
        c.run([&](id<MTLComputeCommandEncoder> e) {
            dispatch(e, "dsa_kv_append", {ka, va, kc, vc}, &p, sizeof p, MTLSizeMake(N, 1, 1), MTLSizeMake(128, 1, 1));
        });
    }

    void dsa_indexer_k_append(const ref::DsaDims& d, int n, const float* k_raw, const float* ln_w, const float* ln_b,
                              float eps, uint8_t* key_rows, float* key_scales) override {
        if (n <= 0) return;
        const size_t N = size_t(n), DI = size_t(d.DI);
        Call c(*this);
        const Arg k = c.in(k_raw, N * DI * 4), w = c.in(ln_w, DI * 4), b = c.in(ln_b, DI * 4);
        const Arg kc = c.out(key_rows, N * DI), ks = c.out(key_scales, N * 4);
        const IKAppendParams p{u32(n), 0u, eps, 0.f, 1u, 1u};
        c.run([&](id<MTLComputeCommandEncoder> e) {
            dispatch(e, "dsa_indexer_k_append", {k, w, b, kc, ks}, &p, sizeof p, MTLSizeMake(N, 1, 1), MTLSizeMake(32, 1, 1));
        });
    }

    void dsa_indexer_topk(const ref::DsaDims& d, int n, int64_t p0, const float* q, const float* w,
                          const uint8_t* key_rows, const float* key_scales, int32_t* idx) override {
        if (n <= 0) return;
        const size_t N = size_t(n), nkeys = size_t(p0) + N, ld = (nkeys + 3) & ~size_t(3);
        Call c(*this);
        const Arg qa = c.in(q, N * size_t(d.HI * d.DI) * 4), wa = c.in(w, N * size_t(d.HI) * 4);
        const Arg kc = c.in(key_rows, nkeys * size_t(d.DI)), ks = c.in(key_scales, nkeys * 4);
        const Arg sc = c.scratch(N * ld * 4);
        const Arg ix = c.out(idx, N * size_t(d.topk) * 4);
        // == ref::indexer_q_quant's ws, bit for bit
        const float ws = float(std::pow(double(d.DI), -0.5) * std::pow(double(d.HI), -0.5));
        const ScoreParams ps{u32(n), u32(p0), u32(int64_t(nkeys)), u32(int64_t(ld)), ws, 0.f};
        const TopkParams pt{u32(n), u32(p0), u32(int64_t(ld)), u32(d.topk)};
        const uint32_t qb = n == 1 ? 1 : 8;
        const char* sk = qb == 1 ? "dsa_indexer_scores_q1" : "dsa_indexer_scores_q8";
        c.run([&](id<MTLComputeCommandEncoder> e) {
            dispatch(e, sk, {qa, wa, kc, ks, sc}, &ps, sizeof ps, MTLSizeMake((nkeys + 255) / 256, (N + qb - 1) / qb, 1),
                     MTLSizeMake(256, 1, 1));
            dispatch(e, "dsa_topk", {sc, ix}, &pt, sizeof pt, MTLSizeMake(N, 1, 1), MTLSizeMake(1024, 1, 1));
        });
    }

    void dsa_sparse_mqa(const ref::DsaDims& d, int n, int64_t p0, const float* q, const uint8_t* k_rows,
                        const uint8_t* v_rows, size_t rb, const int32_t* idx, float* out) override {
        if (n <= 0) return;
        const size_t N = size_t(n), nrows = size_t(p0) + N, qd = size_t(d.HQ) * size_t(d.HD);
        Call c(*this);
        const Arg qa = c.in(q, N * qd * 4), kc = c.in(k_rows, nrows * rb), vc = c.in(v_rows, nrows * rb);
        const Arg ix = c.in(idx, N * size_t(d.topk) * 4);
        const Arg o = c.out(out, N * qd * 4), lse = c.scratch(N * size_t(d.HQ) * 4);
        // nsplit = 1: the split's normalized output IS the final output (no merge pass).
        const MQAParams p{u32(n), u32(p0), u32(d.topk), 1u, 0u, float(std::pow(double(d.HD), -0.5) * 1.4426950408889634)};
        c.run([&](id<MTLComputeCommandEncoder> e) {
            dispatch(e, "dsa_sparse_mqa_mma", {qa, kc, vc, ix, o, lse}, &p, sizeof p, MTLSizeMake(1, N, 1), MTLSizeMake(128, 1, 1));
        });
    }

    void experts(const ExpertShape& s, const ExpertCall* calls, int n_calls) override {
        if (n_calls <= 0) return;
        if (s.latent % 32 || s.hidden % 32) fail("MXFP4 expert dims must be multiples of 32");
        const size_t L = size_t(s.latent), H = size_t(s.hidden);
        Call c(*this);
        struct Bound { Arg w1, w1s, w2, w2s, x, h, y; };
        std::vector<Bound> bs;
        bs.reserve(size_t(n_calls));
        for (int i = 0; i < n_calls; ++i) {
            const uint8_t* sp = calls[i].span;
            bs.push_back(Bound{c.in(sp + s.w1, H * L / 2), c.in(sp + s.w1s, H * L / 32), c.in(sp + s.w2, L * H / 2),
                               c.in(sp + s.w2s, L * H / 32), c.in(calls[i].x, L * 4), c.scratch(H * 4),
                               c.out(calls[i].y, L * 4)});
        }
        const MatvecParams p1{u32(int64_t(H)), u32(int64_t(L))}, p2{u32(int64_t(L)), u32(int64_t(H))};
        const ActParams pa{u32(int64_t(H)), s.clamp};
        c.run([&](id<MTLComputeCommandEncoder> e) {
            constexpr size_t NSG = 4;
            for (const Bound& b : bs) {
                dispatch(e, "mxfp4_matvec_f32", {b.w1, b.w1s, b.x, b.h}, &p1, sizeof p1, MTLSizeMake((H + NSG - 1) / NSG, 1, 1),
                         MTLSizeMake(32 * NSG, 1, 1));
                dispatch(e, "ffn_act", {b.h}, &pa, sizeof pa, MTLSizeMake((H + 63) / 64, 1, 1), MTLSizeMake(64, 1, 1));
                dispatch(e, "mxfp4_matvec_f32", {b.w2, b.w2s, b.h, b.y}, &p2, sizeof p2, MTLSizeMake((L + NSG - 1) / NSG, 1, 1),
                         MTLSizeMake(32 * NSG, 1, 1));
            }
        });
    }

private:
    struct Region { uintptr_t base; size_t len; id<MTLBuffer> buf; };
    struct Arg { id<MTLBuffer> buf; NSUInteger off; };

    // One op: staging (bump allocator over a shared scratch buffer), encode, wait, copy back.
    class Call {
    public:
        explicit Call(MetalBackend& b) : b_(b) { b_.stage_used_ = 0; }
        Arg in(const void* p, size_t bytes) {
            if (!p) fail("null input pointer");
            if (Arg a; b_.resolve(p, bytes, a)) return a;
            Arg a = scratch(bytes);
            std::memcpy(static_cast<uint8_t*>(a.buf.contents) + a.off, p, bytes);
            return a;
        }
        Arg out(void* p, size_t bytes) {
            if (!p) fail("null output pointer");
            if (Arg a; b_.resolve(p, bytes, a)) return a;
            Arg a = scratch(bytes);
            backs_.push_back({p, a, bytes});
            return a;
        }
        Arg io(void* p, size_t bytes) {
            if (!p) fail("null in/out pointer");
            if (Arg a; b_.resolve(p, bytes, a)) return a;
            Arg a = in(p, bytes);
            backs_.push_back({p, a, bytes});
            return a;
        }
        Arg scratch(size_t bytes) { return b_.stage(bytes); }
        void run(const std::function<void(id<MTLComputeCommandEncoder>)>& encode) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [b_.q_ commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
                encode(e);
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) fail("command buffer failed", cb.error);
            }
            for (const Back& k : backs_)
                std::memcpy(k.host, static_cast<const uint8_t*>(k.a.buf.contents) + k.a.off, k.bytes);
            b_.retired_.clear();
        }

    private:
        struct Back { void* host; Arg a; size_t bytes; };
        MetalBackend& b_;
        std::vector<Back> backs_;
    };

    bool resolve(const void* p, size_t bytes, Arg& a) const {
        const uintptr_t u = reinterpret_cast<uintptr_t>(p);
        auto it = regions_.upper_bound(u);
        if (it == regions_.begin()) return false;
        --it;
        const Region& r = it->second;
        if (u < r.base || u + bytes > r.base + r.len) return false;
        a = Arg{r.buf, NSUInteger(u - r.base)};
        return true;
    }

    Arg stage(size_t bytes) {
        const size_t al = 256, need = (bytes + al - 1) / al * al;
        if (!stage_buf_ || stage_used_ + need > stage_buf_.length) {
            if (stage_buf_ && stage_used_ > 0) retired_.push_back(stage_buf_);   // still referenced by this call
            size_t cap = stage_buf_ ? size_t(stage_buf_.length) : size_t(1) << 22;
            while (cap < need) cap *= 2;
            if (stage_buf_ && stage_used_ == 0 && size_t(stage_buf_.length) >= need) cap = stage_buf_.length;
            stage_buf_ = [dev_ newBufferWithLength:cap options:MTLResourceStorageModeShared];
            if (!stage_buf_) fail("scratch allocation failed");
            stage_used_ = 0;
        }
        Arg a{stage_buf_, NSUInteger(stage_used_)};
        stage_used_ += need;
        return a;
    }

    void load(const std::string& path, std::initializer_list<const char*> kernels) {
        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:@(path.c_str()) encoding:NSUTF8StringEncoding error:&err];
        if (!src) fail("cannot read " + path, err);
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        id<MTLLibrary> lib = [dev_ newLibraryWithSource:src options:opts error:&err];
        if (!lib) fail("compile failed: " + path, err);
        for (const char* k : kernels) {
            id<MTLFunction> fn = [lib newFunctionWithName:@(k)];
            if (!fn) fail(std::string("kernel not found: ") + k);
            id<MTLComputePipelineState> ps = [dev_ newComputePipelineStateWithFunction:fn error:&err];
            if (!ps) fail(std::string("pipeline failed: ") + k, err);
            if (ps.threadExecutionWidth != 32) fail("kernels assume 32-wide SIMD-groups");
            pso_[k] = ps;
        }
    }

    void dispatch(id<MTLComputeCommandEncoder> e, const char* kernel, std::initializer_list<Arg> args, const void* params,
                  size_t pbytes, MTLSize grid, MTLSize tg) {
        auto it = pso_.find(kernel);
        if (it == pso_.end()) fail(std::string("unknown kernel ") + kernel);
        if (tg.width * tg.height * tg.depth > it->second.maxTotalThreadsPerThreadgroup)
            fail(std::string("threadgroup too large for ") + kernel);
        [e setComputePipelineState:it->second];
        NSUInteger i = 0;
        for (const Arg& a : args) [e setBuffer:a.buf offset:a.off atIndex:i++];
        [e setBytes:params length:pbytes atIndex:i];
        [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }

    BackendOptions opt_;
    id<MTLDevice> dev_ = nil;
    id<MTLCommandQueue> q_ = nil;
    size_t page_ = 16384;
    std::map<std::string, id<MTLComputePipelineState>> pso_;
    std::map<uintptr_t, Region> regions_;
    id<MTLBuffer> stage_buf_ = nil;
    size_t stage_used_ = 0;
    std::vector<id<MTLBuffer>> retired_;
};

}  // namespace

std::unique_ptr<Backend> make_metal_backend(const BackendOptions& o) { return std::make_unique<MetalBackend>(o); }

}  // namespace nemo
