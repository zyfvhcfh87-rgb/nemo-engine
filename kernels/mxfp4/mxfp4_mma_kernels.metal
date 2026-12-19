// Routed-expert MXFP4 projections on the GPU tensor units (perf-expert-mma round,
// docs/reports/REPORT-perf-expert-mma.md). Compiled separately from mxfp4_kernels.metal: these
// need the Metal 4 language (MetalPerformancePrimitives matmul2d), and mxfp4_kernels.metal keeps
// its own compile options so the decode / grouped SIMD kernels in it stay bit-for-bit what they were.
//
//   Y[c, r] = sum_k X[c, k] * W[r, k]      for the calls c of one expert tile, W = MXFP4 [N, K]
//   W[r, k] = e2m1(nibble(r, k)) * 2^(scale[r, k / 32] - 127)          (mxfp4_kernels.metal layout:
//             packed uint8 [N, K/2], low nibble = even element; scales uint8 [N, K/32])
//
// Work decomposition (the same tile / call tables as mxfp4_matvec_f32_grouped):
//   tiles[tg.y] = {w, s, c0, n}: one expert's weights (byte offsets of the packed nibbles and the
//   scales in W) and its calls c0 .. c0 + n - 1 (n <= TM); xy[c] = {x, y}: element offsets of the
//   call's input row (K floats) in X and output row (N floats) in Y. Threadgroup (tg.x, tg.y)
//   computes rows [tg.x * TN, tg.x * TN + TN) of every call of tile tg.y with ONE cooperative
//   matmul2d<TM, TN, KC> per K step (4 simdgroups, f32 destination). Grid (ceil(N / TN), n_tiles),
//   128 threads. Production shape: TM 16 calls x TN 128 rows x KC 32 (one MXFP4 block per row and
//   step); probe sweep in docs/reports/REPORT-perf-expert-mma.md §2.
//
// Per K step, with register double buffering like kernels/backend/mma_kernels.metal (the loads of
// step k+1 are in flight while the tensor op of step k runs):
//   X  each call's KC floats, gathered through xy (float4 loads; calls >= n are zero) -> half
//      (11-bit significand, |x| < 65504: the latent input is a normed activation, the w2 input
//      is relu^2(clamp * tanh) <= clamp^2). XS: also lo = half(x - hi) (hi + lo ~ 22 bits).
//   W  each row's KC / 2 bytes + KC / 32 scale bytes -> bfloat(e2m1 * 2^(s - 127)), EXACT for every
//      scale byte 2..252 (an e2m1 value has <= 2 significant bits; bf16 has f32's exponent
//      range). Decode: the fp16 bit trick of mxfp4_kernels.metal (sign -> bit 15, the 3 magnitude
//      bits -> fp16 bits 11:9 = e2m1 * 2^-14 exactly, code 1 being the fp16 subnormal) for two
//      codes per 32-bit op, times 2^(s - 113) (s <= 240) or times 2^14 then 2^(s - 127) (s > 240);
//      s = 255 is NaN (spec). s = 0 / 1 give f32 subnormals (may flush; never in real weights);
//      s >= 253 can overflow the largest codes to inf (the SIMD kernels scale after the dot
//      product instead) -- also never in real weights.
//      Word-lane decode (DEC 1, production): the 8 codes of a packed word are decoded as the
//      lane pairs (0,4) (1,5) (2,6) (3,7) of 0x000F000F masks, so within every 8 columns the
//      tile holds K in the order 0 4 1 5 2 6 3 7; X is staged with the same permutation (the
//      product sum is over the same pairs). Fewer ALU ops than byte-wise (DEC 0).
//   Products are exact in f32 (11 x 3 significant bits); the tensor unit accumulates in f32.
//   Not bitwise the SIMD kernels (summation order + fp16 x). A call's result does not depend on
//   the other calls of its tile or its position in the tile (asserted by
//   tests/test_metal_equiv.cpp test_experts_mma and tools/expert_mma_probe.mm --check), so the
//   route is chunk-size invariant.
// Store: the destination tile goes through threadgroup memory (reusing the W buffers), then each
//   (call, row) result is written to Y + xy[c].y + row (float4 when 16-byte aligned), after
//   ffn_act_f when p.act != 0 (the fused w1 epilogue; the same expression as backend_kernels.metal
//   ffn_act). Calls >= n and rows >= N are never stored.
// Requirements (host-checked): K % KC == 0, every x offset % 4 == 0 (16-byte aligned rows),
//   W + w and W + s offsets with 8-byte aligned packed rows (K / 2 % 8 == 0).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct ExpMmaParams { uint N; uint K; uint n_tiles; uint act; float clamp; };
struct GroupTile { ulong w; ulong s; uint c0; uint n; };   // == mxfp4_kernels.metal GroupTile (24 B)
struct CallXY { ulong x; ulong y; };

#define EMMA_NT 128   // threads per threadgroup (4 simdgroups)

inline float emma_act(float x, float c) {   // == backend_kernels.metal ffn_act_f
    const float y = c > 0.0f ? c * tanh(x / c) : x;
    const float r = max(y, 0.0f);
    return r * r;
}

// Two codes in 16-bit lanes (bits 3:0 and 19:16 of v) -> e2m1 * 2^-14 as fp16 bits, exact.
inline uint emma_lane_bits(uint v) { return ((v & 0x00080008u) << 12) | ((v & 0x00070007u) << 9); }

// 8 codes of a packed word (nibble i = element i) times the block scale -> 4 bf16 pairs (exact).
// DEC 0: pairs (0,1) (2,3) (4,5) (6,7) (element order); DEC 1: (0,4) (1,5) (2,6) (3,7).
// fold: 2^(s - 113) for s <= 240; slow (s > 240): 2^14 (exact e2m1) then sc = 2^(s - 127).
template <uint DEC, typename WT>
inline void emma_dec8(uint w, float fold, bool slow, float sc, thread vec<WT, 2>* d) {
    for (uint i = 0; i < 4u; ++i) {
        uint hb;
        if (DEC == 1) {
            hb = emma_lane_bits((w >> (4u * i)) & 0x000F000Fu);
        } else {
            const uint by = (w >> (8u * i)) & 0xFFu;
            hb = ((by & 0x08u) << 12) | ((by & 0x07u) << 9) | ((by & 0x80u) << 24) | ((by & 0x70u) << 21);
        }
        const float2 f = float2(as_type<half2>(hb));
        // (a branch, not a select: s > 240 never occurs in real weights, and computing both
        // products cost ~15% of the kernel in the probe)
        if (slow) {
            d[i] = vec<WT, 2>((f * 16384.0f) * sc);
        } else {
            d[i] = vec<WT, 2>(f * fold);
        }
    }
}

constexpr uint emma_xu(uint TM, uint KC) { return TM * KC / 8; }    // 8-float (2 x float4) units of the X tile
constexpr uint emma_wu(uint TN, uint KC) { return TN * KC / 16; }   // 16-code (uint2) units of the W tile
constexpr uint emma_pt(uint u) { return (u + EMMA_NT - 1) / EMMA_NT; }   // per thread

template <uint TM, uint TN, uint KC>
struct EmmaStage {
    float4 x[2 * emma_pt(emma_xu(TM, KC))];
    uint2 w[emma_pt(emma_wu(TN, KC))];
    uint s[emma_pt(emma_wu(TN, KC))];
};

// ABL (probe ablations only; 0 in production): 1 = no tensor op, 2 = no W decode (raw bits), 3 = no X loads
template <uint TM, uint TN, uint KC, bool XS, uint DEC, typename XT, typename WT, uint ABL>
inline void emma_tile(device const uchar* W, device const float* X, device float* Y, device const GroupTile* tiles,
                      device const CallXY* xy, constant ExpMmaParams& p, uint2 tg, uint tid, threadgroup XT* xs,
                      threadgroup XT* xl, threadgroup WT* ws, threadgroup float* ys) {
    using St = EmmaStage<TM, TN, KC>;
    constexpr uint XU = emma_xu(TM, KC), XPT = emma_pt(XU), WU = emma_wu(TN, KC), WPT = emma_pt(WU);
    const GroupTile t = tiles[tg.y];
    const uint nt = min(t.n, TM), r0 = tg.x * TN;
    // Fixed per-thread load slots: X unit i -> (call i / (KC/8), 8 columns i % (KC/8)); W unit i ->
    // (row i / (KC/16), 16-code segment i % (KC/16)).
    device const float* xsrc[XPT];
    bool xon[XPT];
    for (uint j = 0; j < XPT; ++j) {
        const uint i = tid + EMMA_NT * j, tok = i / (KC / 8), c8 = i % (KC / 8);
        xon[j] = i < XU && tok < nt;
        xsrc[j] = X + (xon[j] ? xy[t.c0 + tok].x : 0ul) + 8u * c8;
    }
    device const uchar* wsrc[WPT];
    device const uchar* ssrc[WPT];
    bool won[WPT];
    const ulong rowb = p.K / 2u, rows = p.K / 32u;
    for (uint j = 0; j < WPT; ++j) {
        const uint i = tid + EMMA_NT * j, row = i / (KC / 16), seg = i % (KC / 16), r = r0 + row;
        won[j] = i < WU && r < p.N;
        wsrc[j] = W + t.w + (won[j] ? ulong(r) * rowb : 0ul) + 8u * seg;   // + k0 / 2 per step
        ssrc[j] = W + t.s + (won[j] ? ulong(r) * rows : 0ul) + seg / 2u;   // + k0 / 32 per step
    }
    auto load = [&](thread St& st, uint k0) {
        for (uint j = 0; j < XPT; ++j) {
            const bool on = ABL != 3 && xon[j];
            st.x[2 * j] = on ? *reinterpret_cast<device const float4*>(xsrc[j] + k0) : float4(0.0f);
            st.x[2 * j + 1] = on ? *reinterpret_cast<device const float4*>(xsrc[j] + k0 + 4u) : float4(0.0f);
        }
        for (uint j = 0; j < WPT; ++j) {
            st.w[j] = won[j] ? *reinterpret_cast<device const uint2*>(wsrc[j] + k0 / 2u) : uint2(0u);
            st.s[j] = won[j] ? uint(ssrc[j][k0 / 32u]) : 127u;
        }
    };
    auto store = [&](thread const St& st, uint buf) {
        using X4 = vec<XT, 4>;
        threadgroup XT* xd = xs + buf * TM * KC;
        threadgroup XT* ld = xl + buf * TM * KC;
        for (uint j = 0; j < XPT; ++j) {
            const uint i = tid + EMMA_NT * j;
            if (i < XU) {
                const uint tok = i / (KC / 8), c8 = i % (KC / 8);
                const float4 a = st.x[2 * j], b = st.x[2 * j + 1];
                // DEC 1: columns 0 4 1 5 | 2 6 3 7 of the 8 (the W lane order)
                const float4 u = DEC == 1 ? float4(a.x, b.x, a.y, b.y) : a, v = DEC == 1 ? float4(a.z, b.z, a.w, b.w) : b;
                const X4 hu = X4(u), hv = X4(v);
                threadgroup X4* o = reinterpret_cast<threadgroup X4*>(xd + tok * KC + 8u * c8);
                o[0] = hu;
                o[1] = hv;
                if (XS) {
                    threadgroup X4* ol = reinterpret_cast<threadgroup X4*>(ld + tok * KC + 8u * c8);
                    ol[0] = X4(u - float4(hu));
                    ol[1] = X4(v - float4(hv));
                }
            }
        }
        threadgroup WT* wd = ws + buf * TN * KC;
        for (uint j = 0; j < WPT; ++j) {
            const uint i = tid + EMMA_NT * j;
            if (i < WU) {
                const uint row = i / (KC / 16), seg = i % (KC / 16), sb = st.s[j];
                const bool slow = sb > 240u;
                const float fold = as_type<float>((min(sb, 240u) + 14u) << 23);
                const float sc = as_type<float>(sb == 255u ? 0x7FC00000u : sb == 0u ? 0x00400000u : sb << 23);
                vec<WT, 2> d[8];
                if (ABL == 2) {
                    for (uint q = 0; q < 8u; ++q) d[q] = as_type<vec<WT, 2>>(q < 4u ? st.w[j].x : st.w[j].y);
                } else {
                    emma_dec8<DEC, WT>(st.w[j].x, fold, slow, sc, d);
                    emma_dec8<DEC, WT>(st.w[j].y, fold, slow, sc, d + 4);
                }
                threadgroup vec<WT, 2>* o = reinterpret_cast<threadgroup vec<WT, 2>*>(wd + row * KC + 16u * seg);
                for (uint q = 0; q < 8u; ++q) o[q] = d[q];
            }
        }
    };
    constexpr auto desc = matmul2d_descriptor(TM, TN, KC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using TX = tensor<threadgroup XT, dextents<int32_t, 2>, tensor_inline>;
    using TW = tensor<threadgroup WT, dextents<int32_t, 2>, tensor_inline>;
    TX tx0(xs, dextents<int32_t, 2>(KC, TM)), tx1(xs + TM * KC, dextents<int32_t, 2>(KC, TM));
    TX tl0(xl, dextents<int32_t, 2>(KC, TM)), tl1(xl + TM * KC, dextents<int32_t, 2>(KC, TM));
    TW tw0(ws, dextents<int32_t, 2>(KC, TN)), tw1(ws + TN * KC, dextents<int32_t, 2>(KC, TN));
    auto acc = op.template get_destination_cooperative_tensor<TX, TW, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    St st;
    load(st, 0u);
    store(st, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint buf = 0;
    for (uint k0 = 0; k0 < p.K; k0 += KC) {
        const bool more = k0 + KC < p.K;
        if (more) load(st, k0 + KC);   // in flight during the tensor op
        if (ABL == 1) {
        } else if (buf == 0) {
            op.run(tx0, tw0, acc);
            if (XS) op.run(tl0, tw0, acc);
        } else {
            op.run(tx1, tw1, acc);
            if (XS) op.run(tl1, tw1, acc);
        }
        if (more) store(st, buf ^ 1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1u;
    }
    // destination -> threadgroup tile [TM calls][TN rows] (the W buffers: free after the last
    // barrier) -> each call's output row
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> ty(ys, dextents<int32_t, 2>(TN, TM));
    acc.store(ty);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint ne = min(uint(TN), p.N - r0);
    for (uint i = tid; i < TM * TN / 4u; i += EMMA_NT) {
        const uint tok = i / (TN / 4u), q4 = i % (TN / 4u), r = 4u * q4;
        if (tok >= nt || r >= ne) continue;
        float4 v = *reinterpret_cast<threadgroup const float4*>(ys + tok * TN + r);
        if (p.act) v = float4(emma_act(v.x, p.clamp), emma_act(v.y, p.clamp), emma_act(v.z, p.clamp), emma_act(v.w, p.clamp));
        device float* y = Y + xy[t.c0 + tok].y + r0 + r;
        if (r + 4u <= ne && (ulong(y) & 15ul) == 0ul) {
            *reinterpret_cast<device float4*>(y) = v;
        } else {
            for (uint e = 0; e < 4u && r + e < ne; ++e) y[e] = v[e];
        }
    }
}

#define EMMA_KERNEL_A(NAME, TM, TN, KC, XS, DEC, XT, WT, ABL)                                                    \
    kernel void NAME(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],                  \
                     device float* Y [[buffer(2)]], device const GroupTile* tiles [[buffer(3)]],                \
                     device const CallXY* xy [[buffer(4)]], constant ExpMmaParams& p [[buffer(5)]],             \
                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {     \
        threadgroup XT xs[2 * TM * KC];                                                                          \
        threadgroup XT xl[XS ? 2 * TM * KC : 1];                                                                 \
        /* the W double buffer, reused as the [TM][TN] f32 store tile after the K loop */                        \
        threadgroup float wy[(TN * KC > TM * TN) ? TN * KC : TM * TN];                                           \
        emma_tile<TM, TN, KC, XS, DEC, XT, WT, ABL>(W, X, Y, tiles, xy, p, tg, tid, xs, xl,                      \
                                                    reinterpret_cast<threadgroup WT*>(wy), wy);                  \
    }
#define EMMA_KERNEL(NAME, TM, TN, KC, XS) EMMA_KERNEL_A(NAME, TM, TN, KC, XS, 1, half, bfloat, 0)

// Production kernels (backend_metal.mm experts(), BackendOptions::mma_experts_min): fp16 x, and
// x as fp16 hi + lo (BackendOptions::mma_experts_xs).
EMMA_KERNEL(mxfp4_mma_t16, 16, 128, 32, false)
EMMA_KERNEL(mxfp4_mma_t16_xs, 16, 128, 32, true)

#ifdef EMMA_PROBE_VARIANTS   // tools/expert_mma_probe.mm tile-shape / decode sweep
EMMA_KERNEL_A(emma_t16_n128_k32_dec0, 16, 128, 32, false, 0, half, bfloat, 0)
EMMA_KERNEL(emma_t8_n128_k32, 8, 128, 32, false)
EMMA_KERNEL(emma_t16_n64_k32, 16, 64, 32, false)
EMMA_KERNEL(emma_t16_n64_k64, 16, 64, 64, false)
EMMA_KERNEL(emma_t16_n32_k32, 16, 32, 32, false)
EMMA_KERNEL(emma_t32_n64_k32, 32, 64, 32, false)
EMMA_KERNEL(emma_t32_n128_k32, 32, 128, 32, false)
EMMA_KERNEL(emma_t64_n64_k32, 64, 64, 32, false)
EMMA_KERNEL_A(emma_t16_n128_k32_hh, 16, 128, 32, false, 1, half, half, 0)       // speed only: W in fp16 is NOT exact
EMMA_KERNEL_A(emma_t16_n128_k32_bb, 16, 128, 32, false, 1, bfloat, bfloat, 0)   // x in bf16 (8-bit significand)
EMMA_KERNEL_A(emma_abl_nomma, 16, 128, 32, false, 1, half, bfloat, 1)
EMMA_KERNEL_A(emma_abl_nodec, 16, 128, 32, false, 1, half, bfloat, 2)
EMMA_KERNEL_A(emma_abl_nox, 16, 128, 32, false, 1, half, bfloat, 3)
#endif
