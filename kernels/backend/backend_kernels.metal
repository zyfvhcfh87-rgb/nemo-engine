// Glue kernels for the Metal backend (src/core/backend_metal.mm): the dense projections
// and the expert activation. The heavy model ops live in kernels/{gdp,dsa,mxfp4}.
//
//   dense_matvec_{bf16,f32,fp8}  Y[t, r] = sum_c W[r, c] X[t, c], fp32 accumulate.
//       W row-major [rows, cols]: bf16 (ushort bits), f32, or fp8 e4m3fn codes with an f32
//       block scale [s_rows, s_cols] (W = e4m3(code) * scale[r / (rows/s_rows), c / (cols/s_cols)];
//       OCP MXFP8 = (1, 32) blocks, see src/core/cpu_ops.hpp DenseW). The three variants
//       share one reduction (lane-strided fma, then simd_sum), so equal dequantized weights
//       give bitwise-equal outputs across dtypes (e4m3 * pow2 scale is exact in fp32).
//       Grid (ceil(rows / NSG), n) threadgroups of 32*NSG threads: simdgroup = one output
//       row of one token; lanes stride the row (coalesced).
//   ffn_act  in place: x <- relu(c * tanh(x / c))^2 (ClampedReLU2, fork nvidia/mlp.py:32-35;
//       c <= 0: plain relu^2). Matches ref::ffn_act.

#include <metal_stdlib>
using namespace metal;

struct DenseParams { uint rows; uint cols; uint n; uint s_rows; uint s_cols; };

inline float fp8_decode(uint b) {   // == kernels/dsa fp8_decode (exact; e4m3fn, 0x7f/0xff NaN)
    const uint e = (b >> 3) & 15u, m = b & 7u;
    if (e == 15u && m == 7u) return as_type<float>(0x7FC00000u | ((b & 0x80u) << 24));
    const float mag = e == 0u ? float(m) * 0x1p-9f : as_type<float>(((e + 120u) << 23) | (m << 20));
    return as_type<float>(as_type<uint>(mag) | ((b & 0x80u) << 24));
}

struct LoadBF16 {
    device const ushort* w;
    inline float operator()(ulong i, uint, uint) const { return as_type<float>(uint(w[i]) << 16); }
};
struct LoadF32 {
    device const float* w;
    inline float operator()(ulong i, uint, uint) const { return w[i]; }
};
struct LoadFP8 {
    device const uchar* w;
    device const float* scale;
    uint bm, bn, s_cols;
    inline float operator()(ulong i, uint r, uint c) const {
        return fp8_decode(w[i]) * scale[(r / bm) * s_cols + c / bn];
    }
};

template <typename Load>
inline void dense_row(Load ld, device const float* X, device float* Y, constant DenseParams& p, uint row, uint t,
                      uint lane) {
    device const float* x = X + ulong(t) * p.cols;
    const ulong base = ulong(row) * p.cols;
    float acc = 0.0f;
    for (uint c = lane; c < p.cols; c += 32) acc = fma(ld(base + c, row, c), x[c], acc);
    acc = simd_sum(acc);
    if (lane == 0) Y[ulong(t) * p.rows + row] = acc;
}

#define DENSE_ARGS                                                                               \
    constant DenseParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],            \
        uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],     \
        uint lane [[thread_index_in_simdgroup]]

kernel void dense_matvec_bf16(device const ushort* W [[buffer(0)]], device const float* unused_scale [[buffer(1)]],
                              device const float* X [[buffer(2)]], device float* Y [[buffer(3)]], DENSE_ARGS) {
    const uint row = tg.x * nsg + sg;
    if (row >= p.rows || tg.y >= p.n) return;
    dense_row(LoadBF16{W}, X, Y, p, row, tg.y, lane);
}

kernel void dense_matvec_f32(device const float* W [[buffer(0)]], device const float* unused_scale [[buffer(1)]],
                             device const float* X [[buffer(2)]], device float* Y [[buffer(3)]], DENSE_ARGS) {
    const uint row = tg.x * nsg + sg;
    if (row >= p.rows || tg.y >= p.n) return;
    dense_row(LoadF32{W}, X, Y, p, row, tg.y, lane);
}

kernel void dense_matvec_fp8(device const uchar* W [[buffer(0)]], device const float* scale [[buffer(1)]],
                             device const float* X [[buffer(2)]], device float* Y [[buffer(3)]], DENSE_ARGS) {
    const uint row = tg.x * nsg + sg;
    if (row >= p.rows || tg.y >= p.n) return;
    dense_row(LoadFP8{W, scale, p.rows / p.s_rows, p.cols / p.s_cols, p.s_cols}, X, Y, p, row, tg.y, lane);
}

// Load-time int8 codes (dense-quant round): the per-element fallback of the wide i8
// kernels when an operand is not 16-byte aligned. W = code * scale[r / bm, c / bn].
struct LoadI8 {
    device const char* w;
    device const float* scale;
    uint bm, bn, s_cols;
    inline float operator()(ulong i, uint r, uint c) const { return float(w[i]) * scale[(r / bm) * s_cols + c / bn]; }
};

kernel void dense_matvec_i8(device const char* W [[buffer(0)]], device const float* scale [[buffer(1)]],
                            device const float* X [[buffer(2)]], device float* Y [[buffer(3)]], DENSE_ARGS) {
    const uint row = tg.x * nsg + sg;
    if (row >= p.rows || tg.y >= p.n) return;
    dense_row(LoadI8{W, scale, p.rows / p.s_rows, p.cols / p.s_cols, p.s_cols}, X, Y, p, row, tg.y, lane);
}

// ---- readout-class matvecs (lm-head round, REPORT-lmhead.md) ---------------------------
// The lm head is a 262144 x 3072 matrix streamed once per token: the plain kernel above
// loads 2 B per lane per iteration and reached ~200-400 GB/s. These load 8 B (4 bf16) or
// 16 B (16 int8) per lane, which is what saturates DRAM on the M5 Max (probe, report §2).
// One simdgroup = one output row; lanes stride the row in vector units. TB tokens per
// pass (1 for decode; 8 when n > 1, e.g. MTP verify / logits_all) so W is read once per
// TB tokens instead of once per token. TB = 2 / 4 (perf-verify-gate round, BackendOptions::
// wide_small_tb): the same template for 2-token / 3-4-token verify forwards -- 2 / 4
// accumulators instead of 8 predicated ones; per token the identical fma sequence and
// simd_sum, so bitwise the TB = 1 / 8 passes (test_metal_equiv). Same fp32 math as dense_row (bf16 widened exactly;
// int8 * block scale), different summation order (4- / 16-wide partial dots).
//   dense_matvec_bf16_wide_t{1,8}  W bf16 [rows, cols], cols % 4 == 0, 8 B-aligned rows
//   dense_matvec_i8_wide_t{1,8}    W int8 [rows, cols] + f32 scale [s_rows, s_cols]:
//                                  W = code * scale[r / bm, c / bn]; cols % 16 == 0 and
//                                  bn % 16 == 0 (a 16-code vector never straddles a block)
// Grid (ceil(rows / NSG), ceil(n / TB)); Y[t, r] as dense_matvec_*.
inline float4 bf16x4(uint2 q) {   // little-endian: element 2j in the low half of word j
    return float4(as_type<float>(q.x << 16), as_type<float>(q.x & 0xFFFF0000u), as_type<float>(q.y << 16),
                  as_type<float>(q.y & 0xFFFF0000u));
}

// *_wide_dot: the row's simd-summed dot products for tokens t0 .. t0 + TB - 1 (every lane
// holds them); *_wide_row stores them (lane 0). Split so the epilogue kernels (dense-wide
// round) share the exact reduction code.
template <uint TB>
inline void bf16_wide_dot(device const uint2* W, device const float4* X, constant DenseParams& p, uint row, uint t0,
                          uint lane, thread float* res) {
    const uint nv = p.cols / 4, nt = min(TB, p.n - t0);
    device const uint2* w = W + ulong(row) * nv;
    device const float4* x = X + ulong(t0) * nv;
    float acc[TB];
    for (uint t = 0; t < TB; ++t) acc[t] = 0.0f;
    for (uint v = lane; v < nv; v += 32) {
        const float4 a = bf16x4(w[v]);
        for (uint t = 0; t < TB; ++t)
            if (t < nt) acc[t] += dot(a, x[ulong(t) * nv + v]);
    }
    for (uint t = 0; t < TB; ++t) res[t] = simd_sum(acc[t]);
}

template <uint TB>
inline void wide_store(thread const float* res, device float* Y, constant DenseParams& p, uint row, uint t0, uint lane) {
    const uint nt = min(TB, p.n - t0);
    for (uint t = 0; t < TB; ++t)
        if (lane == 0 && t < nt) Y[ulong(t0 + t) * p.rows + row] = res[t];
}

template <uint TB>
inline void bf16_wide_row(device const uint2* W, device const float4* X, device float* Y, constant DenseParams& p,
                          uint row, uint t0, uint lane) {
    float res[TB];
    bf16_wide_dot<TB>(W, X, p, row, t0, lane, res);
    wide_store<TB>(res, Y, p, row, t0, lane);
}

template <uint TB>
inline void i8_wide_dot(device const uint4* W, device const float* S, device const float4* X, constant DenseParams& p,
                        uint row, uint t0, uint lane, thread float* res) {
    const uint nv = p.cols / 16, nx = p.cols / 4, nt = min(TB, p.n - t0);
    const uint bm = p.rows / p.s_rows, bv = (p.cols / p.s_cols) / 16;   // 16-code vectors per scale block
    device const uint4* w = W + ulong(row) * nv;
    device const float* srow = S + ulong(row / bm) * p.s_cols;
    device const float4* x = X + ulong(t0) * nx;
    float acc[TB];
    for (uint t = 0; t < TB; ++t) acc[t] = 0.0f;
    for (uint v = lane; v < nv; v += 32) {
        const uint4 q = w[v];
        const float4 a = float4(as_type<char4>(q.x)), b = float4(as_type<char4>(q.y));
        const float4 c = float4(as_type<char4>(q.z)), d = float4(as_type<char4>(q.w));
        const float s = srow[v / bv];
        for (uint t = 0; t < TB; ++t)
            if (t < nt) {
                device const float4* xt = x + ulong(t) * nx + 4 * v;
                acc[t] = fma(s, dot(a, xt[0]) + dot(b, xt[1]) + dot(c, xt[2]) + dot(d, xt[3]), acc[t]);
            }
    }
    for (uint t = 0; t < TB; ++t) res[t] = simd_sum(acc[t]);
}

template <uint TB>
inline void i8_wide_row(device const uint4* W, device const float* S, device const float4* X, device float* Y,
                        constant DenseParams& p, uint row, uint t0, uint lane) {
    float res[TB];
    i8_wide_dot<TB>(W, S, X, p, row, t0, lane, res);
    wide_store<TB>(res, Y, p, row, t0, lane);
}

// ---- wide FP8 (dense-quant round, REPORT-dense-quant.md) -------------------------------
// The load-time e4m3 projections (BF16 + qscale_weight, cpu_ops.hpp DenseW) read 1 B per
// lane per iteration in dense_row: ~160 GB/s on the real model. Here a lane loads 16 codes
// (one uint4) and decodes them exactly through fp16: e4m3 (s eeee mmm, bias 7) placed as
// fp16 bits (s 0eeee mmm0000000, bias 15) is the same number times 2^-8 -- normals and
// subnormals alike (e4m3 subnormal m * 2^-9 == fp16 subnormal (m << 7) * 2^-24 * 2^8);
// the 2^8 is folded into the (pow2) block scale. Not decoded: the NaN codes 0x7f / 0xff
// (load-time encoding clamps to +-448 and never emits them; they would read as +-480).
//   dense_matvec_fp8_wide_t{1,8}  W e4m3 [rows, cols] + f32 scale [s_rows, s_cols];
//                                 cols % 16 == 0 and bn % 16 == 0 (as the i8 kernels)
inline float4 fp8x4(uint q) {   // 4 e4m3 codes (byte j = element j) -> 4 floats * 2^-8
    const uint h0 = ((q & 0x80u) << 8) | ((q & 0x7fu) << 7) | ((q & 0x8000u) << 16) | ((q & 0x7f00u) << 15);
    const uint r = q >> 16;
    const uint h1 = ((r & 0x80u) << 8) | ((r & 0x7fu) << 7) | ((r & 0x8000u) << 16) | ((r & 0x7f00u) << 15);
    return float4(float2(as_type<half2>(h0)), float2(as_type<half2>(h1)));
}

template <uint TB>
inline void fp8_wide_dot(device const uint4* W, device const float* S, device const float4* X, constant DenseParams& p,
                         uint row, uint t0, uint lane, thread float* res) {
    const uint nv = p.cols / 16, nx = p.cols / 4, nt = min(TB, p.n - t0);
    const uint bm = p.rows / p.s_rows, bv = (p.cols / p.s_cols) / 16;   // 16-code vectors per scale block
    device const uint4* w = W + ulong(row) * nv;
    device const float* srow = S + ulong(row / bm) * p.s_cols;
    device const float4* x = X + ulong(t0) * nx;
    float acc[TB];
    for (uint t = 0; t < TB; ++t) acc[t] = 0.0f;
    for (uint v = lane; v < nv; v += 32) {
        const uint4 q = w[v];
        const float4 a = fp8x4(q.x), b = fp8x4(q.y), c = fp8x4(q.z), d = fp8x4(q.w);
        const float s = srow[v / bv] * 256.0f;   // pow2 * 2^8: exact
        for (uint t = 0; t < TB; ++t)
            if (t < nt) {
                device const float4* xt = x + ulong(t) * nx + 4 * v;
                acc[t] = fma(s, dot(a, xt[0]) + dot(b, xt[1]) + dot(c, xt[2]) + dot(d, xt[3]), acc[t]);
            }
    }
    for (uint t = 0; t < TB; ++t) res[t] = simd_sum(acc[t]);
}

template <uint TB>
inline void fp8_wide_row(device const uint4* W, device const float* S, device const float4* X, device float* Y,
                         constant DenseParams& p, uint row, uint t0, uint lane) {
    float res[TB];
    fp8_wide_dot<TB>(W, S, X, p, row, t0, lane, res);
    wide_store<TB>(res, Y, p, row, t0, lane);
}

#define WIDE_KERNELS(TB)                                                                                            \
    kernel void dense_matvec_fp8_wide_t##TB(device const uint4* W [[buffer(0)]], device const float* scale [[buffer(1)]], \
                                            device const float4* X [[buffer(2)]], device float* Y [[buffer(3)]],    \
                                            DENSE_ARGS) {                                                           \
        const uint row = tg.x * nsg + sg, t0 = tg.y * TB;                                                           \
        if (row >= p.rows || t0 >= p.n) return;                                                                     \
        fp8_wide_row<TB>(W, scale, X, Y, p, row, t0, lane);                                                         \
    }                                                                                                               \
    kernel void dense_matvec_bf16_wide_t##TB(device const uint2* W [[buffer(0)]],                                   \
                                             device const float* unused_scale [[buffer(1)]],                        \
                                             device const float4* X [[buffer(2)]], device float* Y [[buffer(3)]],   \
                                             DENSE_ARGS) {                                                          \
        const uint row = tg.x * nsg + sg, t0 = tg.y * TB;                                                           \
        if (row >= p.rows || t0 >= p.n) return;                                                                     \
        bf16_wide_row<TB>(W, X, Y, p, row, t0, lane);                                                               \
    }                                                                                                               \
    kernel void dense_matvec_i8_wide_t##TB(device const uint4* W [[buffer(0)]], device const float* scale [[buffer(1)]], \
                                           device const float4* X [[buffer(2)]], device float* Y [[buffer(3)]],     \
                                           DENSE_ARGS) {                                                            \
        const uint row = tg.x * nsg + sg, t0 = tg.y * TB;                                                           \
        if (row >= p.rows || t0 >= p.n) return;                                                                     \
        i8_wide_row<TB>(W, scale, X, Y, p, row, t0, lane);                                                          \
    }
WIDE_KERNELS(1)
WIDE_KERNELS(2)
WIDE_KERNELS(4)
WIDE_KERNELS(8)

// ---- grouped wide matvecs (dense-wide round, REPORT-densewide.md) ----------------------
// Several projections of the SAME X in one dispatch (GDP q/k/v/beta/decay/z, DSA q/k/v +
// indexer k/weights, MoE router gate(s) + latent down). In a serial encoder every dispatch
// pays ~3-5 us of launch, ramp-up and drain on the M5 Max -- more than the whole runtime
// of the small gates and a quarter of a 3072 x 3072 int8 matvec -- while the wide kernels
// themselves already stream at the load-only ceiling. Entry e owns grid.x threadgroups
// [tg0, tg0 + ceil(rows / NSG)); each simdgroup runs the unchanged {i8,fp8,bf16}_wide_row
// on its row, so every output is bitwise the single-matrix dispatch's.
// W / scale / Y live in up to GROUP_SLOTS bound buffers (slot index + byte offset per entry).
#define GROUP_MAX 8
#define GROUP_SLOTS 6
struct GroupEntry {
    DenseParams p;   // rows, cols, n, s_rows, s_cols of this matrix
    uint dt;         // 0 int8, 1 fp8 e4m3, 2 bf16
    uint tg0;        // first threadgroup (grid.x) of this entry
    uint slots;      // W slot | scale slot << 4 | Y slot << 8
    ulong w, s, y;   // byte offsets of W / scale / Y in their slots
};
struct GroupParams { uint n_entries; uint pad0, pad1, pad2; GroupEntry e[GROUP_MAX]; };

inline device uchar* group_slot(uint i, device uchar* b0, device uchar* b1, device uchar* b2, device uchar* b3,
                                device uchar* b4, device uchar* b5) {
    return i == 0 ? b0 : i == 1 ? b1 : i == 2 ? b2 : i == 3 ? b3 : i == 4 ? b4 : b5;
}

#define GROUP_KERNEL(TB)                                                                                            \
    kernel void dense_group_wide_t##TB(device uchar* b0 [[buffer(0)]], device uchar* b1 [[buffer(1)]],              \
                                       device uchar* b2 [[buffer(2)]], device uchar* b3 [[buffer(3)]],              \
                                       device uchar* b4 [[buffer(4)]], device uchar* b5 [[buffer(5)]],              \
                                       device const float4* X [[buffer(6)]], constant GroupParams& g [[buffer(7)]], \
                                       uint2 tg [[threadgroup_position_in_grid]],                                   \
                                       uint sg [[simdgroup_index_in_threadgroup]],                                  \
                                       uint nsg [[simdgroups_per_threadgroup]],                                     \
                                       uint lane [[thread_index_in_simdgroup]]) {                                   \
        uint e = 0;                                                                                                 \
        while (e + 1 < g.n_entries && tg.x >= g.e[e + 1].tg0) ++e;                                                  \
        constant GroupEntry& E = g.e[e];                                                                            \
        const uint row = (tg.x - E.tg0) * nsg + sg, t0 = tg.y * TB;                                                 \
        if (row >= E.p.rows || t0 >= E.p.n) return;                                                                 \
        device uchar* wb = group_slot(E.slots & 15u, b0, b1, b2, b3, b4, b5) + E.w;                                 \
        device uchar* sb = group_slot((E.slots >> 4) & 15u, b0, b1, b2, b3, b4, b5) + E.s;                          \
        device float* Y = reinterpret_cast<device float*>(group_slot((E.slots >> 8) & 15u, b0, b1, b2, b3, b4, b5) + E.y); \
        device const float* S = reinterpret_cast<device const float*>(sb);                                          \
        if (E.dt == 0u)                                                                                             \
            i8_wide_row<TB>(reinterpret_cast<device const uint4*>(wb), S, X, Y, E.p, row, t0, lane);                \
        else if (E.dt == 1u)                                                                                        \
            fp8_wide_row<TB>(reinterpret_cast<device const uint4*>(wb), S, X, Y, E.p, row, t0, lane);               \
        else                                                                                                        \
            bf16_wide_row<TB>(reinterpret_cast<device const uint2*>(wb), X, Y, E.p, row, t0, lane);                 \
    }
GROUP_KERNEL(1)
GROUP_KERNEL(2)
GROUP_KERNEL(4)
GROUP_KERNEL(8)

struct ActParams { uint n; float c; };

inline float ffn_act_f(float x, float c) {   // shared with the matmul epilogue (bitwise the same code)
    const float y = c > 0.0f ? c * tanh(x / c) : x;
    const float r = max(y, 0.0f);
    return r * r;
}

kernel void ffn_act(device float* h [[buffer(0)]], constant ActParams& p [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    h[i] = ffn_act_f(h[i], p.c);
}

// Token-tiled dense projections (prefill / verify, n > 1): one simdgroup = one output row
// of up to DENSE_TILE tokens. Each weight element is loaded / dequantized ONCE per tile and
// fed to every token's accumulator with the same fma(w, x, acc) in the same lane-strided
// order and the same simd_sum as dense_row, so every Y[t, r] is bitwise dense_matvec_*'s
// (asserted by tests/test_metal_equiv.cpp). Grid (ceil(rows / NSG), ceil(n / DENSE_TILE)).
#ifndef DENSE_TILE
#define DENSE_TILE 8
#endif
template <typename Load>
inline void dense_row_tiled(Load ld, device const float* X, device float* Y, constant DenseParams& p, uint row,
                            uint t0, uint lane) {
    const uint nt = min(uint(DENSE_TILE), p.n - t0);
    const ulong base = ulong(row) * p.cols;
    device const float* x = X + ulong(t0) * p.cols;
    float acc[DENSE_TILE];
    for (uint j = 0; j < DENSE_TILE; ++j) acc[j] = 0.0f;
    for (uint c = lane; c < p.cols; c += 32) {
        const float w = ld(base + c, row, c);
        for (uint j = 0; j < DENSE_TILE; ++j) {
            if (j < nt) acc[j] = fma(w, x[ulong(j) * p.cols + c], acc[j]);
        }
    }
    for (uint j = 0; j < DENSE_TILE; ++j) {
        if (j < nt) {
            const float v = simd_sum(acc[j]);
            if (lane == 0) Y[ulong(t0 + j) * p.rows + row] = v;
        }
    }
}

kernel void dense_matmul_bf16_t(device const ushort* W [[buffer(0)]], device const float* unused_scale [[buffer(1)]],
                                device const float* X [[buffer(2)]], device float* Y [[buffer(3)]], DENSE_ARGS) {
    const uint row = tg.x * nsg + sg, t0 = tg.y * DENSE_TILE;
    if (row >= p.rows || t0 >= p.n) return;
    dense_row_tiled(LoadBF16{W}, X, Y, p, row, t0, lane);
}

kernel void dense_matmul_f32_t(device const float* W [[buffer(0)]], device const float* unused_scale [[buffer(1)]],
                               device const float* X [[buffer(2)]], device float* Y [[buffer(3)]], DENSE_ARGS) {
    const uint row = tg.x * nsg + sg, t0 = tg.y * DENSE_TILE;
    if (row >= p.rows || t0 >= p.n) return;
    dense_row_tiled(LoadF32{W}, X, Y, p, row, t0, lane);
}

kernel void dense_matmul_fp8_t(device const uchar* W [[buffer(0)]], device const float* scale [[buffer(1)]],
                               device const float* X [[buffer(2)]], device float* Y [[buffer(3)]], DENSE_ARGS) {
    const uint row = tg.x * nsg + sg, t0 = tg.y * DENSE_TILE;
    if (row >= p.rows || t0 >= p.n) return;
    dense_row_tiled(LoadFP8{W, scale, p.rows / p.s_rows, p.cols / p.s_cols, p.s_cols}, X, Y, p, row, t0, lane);
}

kernel void dense_matmul_i8_t(device const char* W [[buffer(0)]], device const float* scale [[buffer(1)]],
                              device const float* X [[buffer(2)]], device float* Y [[buffer(3)]], DENSE_ARGS) {
    const uint row = tg.x * nsg + sg, t0 = tg.y * DENSE_TILE;
    if (row >= p.rows || t0 >= p.n) return;
    dense_row_tiled(LoadI8{W, scale, p.rows / p.s_rows, p.cols / p.s_cols, p.s_cols}, X, Y, p, row, t0, lane);
}

// ---- shuffle-wide small-tile projections (spec-decode round, REPORT-spec-decode.md) -------
// dense_row / dense_row_tiled issue one 2 B (bf16) / 1 B (fp8) load per lane per column step:
// 64 / 32 B per simdgroup load instruction, far below DRAM bandwidth, and the tiled kernel's
// 8 predicated accumulators make a 2-token verify cost ~1.8x a decode step. These kernels do
// EXACTLY the same arithmetic per output -- lane l accumulates columns l, l+32, l+64, ... in
// that order with the same fma(w, x, acc) (w = the same dequantized float), then the same
// simd_sum -- so every Y[t, r] is bitwise dense_matvec_*'s. Only the data movement differs:
//   * the simdgroup reads a 128-column block of a row with ONE wide load per lane (lane j holds
//     columns 4j..4j+3: uint2 = 4 bf16, uint = 4 fp8 codes) and simd_shuffle hands lane l its
//     column 32k+l (k = 0..3) from lane 8k + l/4;
//   * one simdgroup computes R rows x TB tokens, so each x element loaded is reused R times;
//   * fp8 codes decode through half (exact: every e4m3 value is a half; x256 restores the
//     bias) -- bitwise fp8_decode, NaN codes included.
// Columns past the last whole 128-block continue the plain lane-strided loop (same order).
// Out-of-range rows / tokens of a partial tile recompute a valid one and are not stored.
// Requirements (host-checked): cols % 4 == 0; W base 8 B (bf16) / 4 B (fp8) aligned.
// Grid (ceil(rows / (NSG * R)), ceil(n / TB)).
inline float fp8_decode_h(uint b) {   // == fp8_decode(b), bit for bit
    const float v = float(as_type<half>(ushort(((b & 0x80u) << 8) | ((b & 0x7Fu) << 7)))) * 256.0f;
    return (b & 0x7Fu) == 0x7Fu ? as_type<float>(0x7FC00000u | ((b & 0x80u) << 24)) : v;
}

template <uint TB, uint R>
inline void bf16_rows_sw(device const ushort* W, device const float* X, device float* Y, constant DenseParams& p,
                         uint row0, uint t0, uint lane) {
    const uint nt = min(TB, p.n - t0), nr = min(R, p.rows - row0), nb = p.cols / 128;
    device const ushort* w16[R];
    for (uint r = 0; r < R; ++r) w16[r] = W + ulong(row0 + min(r, nr - 1)) * p.cols;
    device const float* x[TB];
    for (uint t = 0; t < TB; ++t) x[t] = X + ulong(t0 + min(t, nt - 1)) * p.cols;
    float acc[R][TB];
    for (uint r = 0; r < R; ++r)
        for (uint t = 0; t < TB; ++t) acc[r][t] = 0.0f;
    const uint src = lane >> 2, odd = lane & 1u, hiw = (lane >> 1) & 1u;
    for (uint b = 0; b < nb; ++b) {
        uint2 v[R];
        for (uint r = 0; r < R; ++r) v[r] = reinterpret_cast<device const uint2*>(w16[r])[b * 32 + lane];
        for (uint k = 0; k < 4; ++k) {
            const uint c = b * 128 + 32 * k + lane;
            float xv[TB];
            for (uint t = 0; t < TB; ++t) xv[t] = x[t][c];
            for (uint r = 0; r < R; ++r) {
                const uint2 s = simd_shuffle(v[r], ushort(src + 8 * k));
                const uint word = hiw ? s.y : s.x;
                const float wv = as_type<float>(odd ? (word & 0xFFFF0000u) : (word << 16));
                for (uint t = 0; t < TB; ++t) acc[r][t] = fma(wv, xv[t], acc[r][t]);
            }
        }
    }
    for (uint c = nb * 128 + lane; c < p.cols; c += 32)
        for (uint r = 0; r < R; ++r) {
            const float wv = as_type<float>(uint(w16[r][c]) << 16);
            for (uint t = 0; t < TB; ++t) acc[r][t] = fma(wv, x[t][c], acc[r][t]);
        }
    for (uint r = 0; r < R; ++r)
        for (uint t = 0; t < TB; ++t) {
            const float s = simd_sum(acc[r][t]);
            if (lane == 0 && r < nr && t < nt) Y[ulong(t0 + t) * p.rows + row0 + r] = s;
        }
}

template <uint TB, uint R>
inline void fp8_rows_sw(device const uchar* W, device const float* S, device const float* X, device float* Y,
                        constant DenseParams& p, uint row0, uint t0, uint lane) {
    const uint nt = min(TB, p.n - t0), nr = min(R, p.rows - row0), nb = p.cols / 128;
    const uint bm = p.rows / p.s_rows, bn = p.cols / p.s_cols;
    device const uchar* w8[R];
    device const float* srow[R];
    for (uint r = 0; r < R; ++r) {
        const uint row = row0 + min(r, nr - 1);
        w8[r] = W + ulong(row) * p.cols;
        srow[r] = S + ulong(row / bm) * p.s_cols;
    }
    device const float* x[TB];
    for (uint t = 0; t < TB; ++t) x[t] = X + ulong(t0 + min(t, nt - 1)) * p.cols;
    float acc[R][TB];
    for (uint r = 0; r < R; ++r)
        for (uint t = 0; t < TB; ++t) acc[r][t] = 0.0f;
    const uint src = lane >> 2, sh = (lane & 3u) * 8u;
    for (uint b = 0; b < nb; ++b) {
        uint v[R];
        for (uint r = 0; r < R; ++r) v[r] = reinterpret_cast<device const uint*>(w8[r])[b * 32 + lane];
        for (uint k = 0; k < 4; ++k) {
            const uint c = b * 128 + 32 * k + lane;
            float xv[TB];
            for (uint t = 0; t < TB; ++t) xv[t] = x[t][c];
            for (uint r = 0; r < R; ++r) {
                const uint s = simd_shuffle(v[r], ushort(src + 8 * k));
                const float wv = fp8_decode_h((s >> sh) & 0xFFu) * srow[r][c / bn];
                for (uint t = 0; t < TB; ++t) acc[r][t] = fma(wv, xv[t], acc[r][t]);
            }
        }
    }
    for (uint c = nb * 128 + lane; c < p.cols; c += 32)
        for (uint r = 0; r < R; ++r) {
            const float wv = fp8_decode_h(w8[r][c]) * srow[r][c / bn];
            for (uint t = 0; t < TB; ++t) acc[r][t] = fma(wv, x[t][c], acc[r][t]);
        }
    for (uint r = 0; r < R; ++r)
        for (uint t = 0; t < TB; ++t) {
            const float s = simd_sum(acc[r][t]);
            if (lane == 0 && r < nr && t < nt) Y[ulong(t0 + t) * p.rows + row0 + r] = s;
        }
}

#define SW_KERNELS(TB, R)                                                                                           \
    kernel void dense_matmul_bf16_sw##TB##r##R(device const ushort* W [[buffer(0)]],                                \
                                               device const float* unused_scale [[buffer(1)]],                      \
                                               device const float* X [[buffer(2)]], device float* Y [[buffer(3)]],  \
                                               DENSE_ARGS) {                                                        \
        const uint row0 = (tg.x * nsg + sg) * R, t0 = tg.y * TB;                                                    \
        if (row0 >= p.rows || t0 >= p.n) return;                                                                    \
        bf16_rows_sw<TB, R>(W, X, Y, p, row0, t0, lane);                                                            \
    }                                                                                                               \
    kernel void dense_matmul_fp8_sw##TB##r##R(device const uchar* W [[buffer(0)]],                                  \
                                              device const float* scale [[buffer(1)]],                              \
                                              device const float* X [[buffer(2)]], device float* Y [[buffer(3)]],   \
                                              DENSE_ARGS) {                                                         \
        const uint row0 = (tg.x * nsg + sg) * R, t0 = tg.y * TB;                                                    \
        if (row0 >= p.rows || t0 >= p.n) return;                                                                    \
        fp8_rows_sw<TB, R>(W, scale, X, Y, p, row0, t0, lane);                                                      \
    }
SW_KERNELS(1, 1)
SW_KERNELS(1, 2)
SW_KERNELS(2, 1)
SW_KERNELS(2, 2)
SW_KERNELS(2, 4)
SW_KERNELS(4, 1)
SW_KERNELS(4, 2)
SW_KERNELS(4, 4)

// ---- wide matvec + fused epilogue (dense-wide round, REPORT-densewide.md) --------------
// Backend::matmul_ep: the elementwise op(s) that follow a projection in the model, applied
// by lane 0 to each (token, row) result instead of 1-3 more serial dispatches:
//   act:   y = ffn_act_f(y, clamp)            == ffn_act               (Y holds y)
//   add:   u = y + A[t, row] -> AO[t, row]    == vec_add(Y, A, AO)
//   S > 0: ST[t, s, row] = ST * r[s] + u * w[s] for s < S   == wide_write (glue_kernels.metal)
// The reduction is the unchanged *_wide_dot, so Y is bitwise the plain wide kernel's, and
// the elementwise math is the same expressions -- the wide_write update under contract(off)
// exactly like its kernel (st*r and u*w rounded separately, then added).
struct EpParams { uint act; float clamp; uint add; uint S; float w[16]; float r[16]; };

#pragma METAL fp contract(off)
inline void ep_wide_write(device float* st, uint D, constant EpParams& ep, float u) {
    for (uint s = 0; s < ep.S; ++s) {
        const ulong i = ulong(s) * D;
        st[i] = st[i] * ep.r[s] + u * ep.w[s];
    }
}
#pragma METAL fp contract(on)

template <uint TB>
inline void ep_store(thread const float* res, device float* Y, constant DenseParams& p, constant EpParams& ep,
                     device const float* A, device float* AO, device float* ST, uint row, uint t0, uint lane) {
    if (lane != 0) return;
    const uint nt = min(TB, p.n - t0);
    for (uint t = 0; t < TB; ++t) {
        if (t >= nt) break;
        const ulong i = ulong(t0 + t) * p.rows + row;
        float y = res[t];
        if (ep.act) y = ffn_act_f(y, ep.clamp);
        Y[i] = y;
        float u = y;
        if (ep.add) {
            u = y + A[i];
            AO[i] = u;
        }
        if (ep.S) ep_wide_write(ST + ulong(t0 + t) * ep.S * p.rows + row, p.rows, ep, u);
    }
}

#define EP_ARGS                                                                                                     \
    constant DenseParams& p [[buffer(4)]], constant EpParams& ep [[buffer(5)]], device const float* A [[buffer(6)]], \
        device float* AO [[buffer(7)]], device float* ST [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],   \
        uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],                       \
        uint lane [[thread_index_in_simdgroup]]
#define EP_KERNELS(TB)                                                                                              \
    kernel void dense_matvec_i8_wide_ep_t##TB(device const uint4* W [[buffer(0)]], device const float* scale [[buffer(1)]], \
                                              device const float4* X [[buffer(2)]], device float* Y [[buffer(3)]], EP_ARGS) { \
        const uint row = tg.x * nsg + sg, t0 = tg.y * TB;                                                           \
        if (row >= p.rows || t0 >= p.n) return;                                                                     \
        float res[TB];                                                                                              \
        i8_wide_dot<TB>(W, scale, X, p, row, t0, lane, res);                                                        \
        ep_store<TB>(res, Y, p, ep, A, AO, ST, row, t0, lane);                                                      \
    }                                                                                                               \
    kernel void dense_matvec_fp8_wide_ep_t##TB(device const uint4* W [[buffer(0)]], device const float* scale [[buffer(1)]], \
                                               device const float4* X [[buffer(2)]], device float* Y [[buffer(3)]], EP_ARGS) { \
        const uint row = tg.x * nsg + sg, t0 = tg.y * TB;                                                           \
        if (row >= p.rows || t0 >= p.n) return;                                                                     \
        float res[TB];                                                                                              \
        fp8_wide_dot<TB>(W, scale, X, p, row, t0, lane, res);                                                       \
        ep_store<TB>(res, Y, p, ep, A, AO, ST, row, t0, lane);                                                      \
    }                                                                                                               \
    kernel void dense_matvec_bf16_wide_ep_t##TB(device const uint2* W [[buffer(0)]],                                \
                                                device const float* unused_scale [[buffer(1)]],                     \
                                                device const float4* X [[buffer(2)]], device float* Y [[buffer(3)]], EP_ARGS) { \
        const uint row = tg.x * nsg + sg, t0 = tg.y * TB;                                                           \
        if (row >= p.rows || t0 >= p.n) return;                                                                     \
        float res[TB];                                                                                              \
        bf16_wide_dot<TB>(W, X, p, row, t0, lane, res);                                                             \
        ep_store<TB>(res, Y, p, ep, A, AO, ST, row, t0, lane);                                                      \
    }
EP_KERNELS(1)
EP_KERNELS(2)
EP_KERNELS(4)
EP_KERNELS(8)
