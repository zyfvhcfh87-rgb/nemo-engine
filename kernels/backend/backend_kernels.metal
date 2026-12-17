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

struct ActParams { uint n; float c; };

kernel void ffn_act(device float* h [[buffer(0)]], constant ActParams& p [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const float x = h[i];
    const float y = p.c > 0.0f ? p.c * tanh(x / p.c) : x;
    const float r = max(y, 0.0f);
    h[i] = r * r;
}
