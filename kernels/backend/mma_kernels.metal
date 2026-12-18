// Prefill dense projections on the GPU tensor units (prefill-mma round, REPORT-prefill-mma.md).
// Compiled separately from backend_kernels.metal: these need the Metal 4 language
// (MetalPerformancePrimitives matmul2d), and backend_kernels.metal keeps its own compile
// options so the decode / verify kernels in it stay bit-for-bit what they were.
//
//   dense_mma_i8   W int8 codes [rows, cols] * f32 scale [s_rows, s_cols] (W = code * scale[r / bm, c / bn])
//   dense_mma_fp8  W e4m3 codes [rows, cols] * f32 scale (the load-time FP8 projections)
//       Y[t, r] = sum_c X[t, c] W[r, c] for a 64-token x 64-row output tile per threadgroup
//       (4 simdgroups, one cooperative matmul2d), K range [z * klen, (z + 1) * klen).
//       Per 32-column K step every thread loads its share of the next X / W tile into registers
//       (double buffering: the loads of step k+1 are in flight while the tensor op of step k
//       runs), then stores them to threadgroup memory:
//         X  f32 -> half (11-bit significand; |x| must stay < 65504 -- every dense input is a
//            normed activation, an attention output or a clamped relu^2 <= 256)
//         W  int8: half(code * scale) (rel. rounding <= 2^-11, far below the int8 step);
//            fp8: bfloat(e4m3 * pow2 scale) -- exact (3-bit mantissa, f32 exponent range).
//       Products accumulate in f32 (matmul2d destination float).
//       Tokens >= n / rows >= rows are zero-filled and never stored (tensor store bounds).
//       klen == cols: Y directly. klen < cols (split K, few row tiles): partial planes
//       Y + z * n * rows, summed in plane order by dense_mma_reduce{,4} (deterministic).
//       Requirements (host-checked): cols % 32 == 0, klen % 32 == 0, (cols / s_cols) % 16 == 0,
//       rows % s_rows == 0; W and X 16-byte aligned. Grid (ceil(rows / 64), ceil(n / 64), splits),
//       128 threads.
//   dense_mma_reduce4 / dense_mma_reduce   Y[i] = sum_{s < splits} P[s * count + i] (float4 / float)
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct MmaParams { uint rows; uint cols; uint n; uint s_rows; uint s_cols; uint klen; };
struct MmaReduceParams { uint count; uint splits; };

#define MMA_TM 64    // tokens per tile
#define MMA_TN 64    // weight rows per tile
#define MMA_KC 32    // K step
#define MMA_NT 128   // threads (4 simdgroups)
#define MMA_XV (MMA_TM * MMA_KC / 4 / MMA_NT)    // float4 of X per thread per step (4)
#define MMA_WV (MMA_TN * MMA_KC / 16 / MMA_NT)   // 16-code vectors of W per thread per step (1)

inline float4 mma_fp8x4(uint q) {   // 4 e4m3 codes -> 4 floats * 2^-8 (exact; == backend_kernels fp8x4)
    const uint h0 = ((q & 0x80u) << 8) | ((q & 0x7fu) << 7) | ((q & 0x8000u) << 16) | ((q & 0x7f00u) << 15);
    const uint r = q >> 16;
    const uint h1 = ((r & 0x80u) << 8) | ((r & 0x7fu) << 7) | ((r & 0x8000u) << 16) | ((r & 0x7f00u) << 15);
    return float4(float2(as_type<half2>(h0)), float2(as_type<half2>(h1)));
}

struct MmaStage {
    float4 x[MMA_XV];
    uint4 w[MMA_WV];
    float s[MMA_WV];
};

template <bool FP8>
inline void mma_load(thread MmaStage& st, device const uchar* W, device const float* S, device const float* X,
                     constant MmaParams& p, uint t0, uint r0, uint k0, uint tid) {
    for (uint j = 0; j < MMA_XV; ++j) {
        const uint i = tid + MMA_NT * j, tok = i / (MMA_KC / 4), c4 = i % (MMA_KC / 4), t = t0 + tok;
        st.x[j] = t < p.n ? *reinterpret_cast<device const float4*>(X + ulong(t) * p.cols + k0 + 4 * c4) : float4(0.0f);
    }
    const uint bm = p.rows / p.s_rows, bn = p.cols / p.s_cols;
    for (uint j = 0; j < MMA_WV; ++j) {
        const uint i = tid + MMA_NT * j, row = i / (MMA_KC / 16), seg = i % (MMA_KC / 16), r = r0 + row;
        const uint c = k0 + 16 * seg;
        if (r < p.rows) {
            st.w[j] = *reinterpret_cast<device const uint4*>(W + ulong(r) * p.cols + c);
            st.s[j] = S[ulong(r / bm) * p.s_cols + c / bn] * (FP8 ? 256.0f : 1.0f);   // fp8: pow2 * 2^8, exact
        } else {
            st.w[j] = uint4(0u);
            st.s[j] = 0.0f;
        }
    }
}

template <bool FP8, typename WT>
inline void mma_store(thread const MmaStage& st, threadgroup half* xs, threadgroup WT* ws, uint tid) {
    for (uint j = 0; j < MMA_XV; ++j) {
        const uint i = tid + MMA_NT * j, tok = i / (MMA_KC / 4), c4 = i % (MMA_KC / 4);
        *reinterpret_cast<threadgroup half4*>(xs + tok * MMA_KC + 4 * c4) = half4(st.x[j]);
    }
    using V4 = vec<WT, 4>;
    for (uint j = 0; j < MMA_WV; ++j) {
        const uint i = tid + MMA_NT * j, row = i / (MMA_KC / 16), seg = i % (MMA_KC / 16);
        threadgroup V4* d = reinterpret_cast<threadgroup V4*>(ws + row * MMA_KC + 16 * seg);
        const uint4 q = st.w[j];
        const float s = st.s[j];
        if (FP8) {
            d[0] = V4(mma_fp8x4(q.x) * s);
            d[1] = V4(mma_fp8x4(q.y) * s);
            d[2] = V4(mma_fp8x4(q.z) * s);
            d[3] = V4(mma_fp8x4(q.w) * s);
        } else {
            d[0] = V4(float4(as_type<char4>(q.x)) * s);
            d[1] = V4(float4(as_type<char4>(q.y)) * s);
            d[2] = V4(float4(as_type<char4>(q.z)) * s);
            d[3] = V4(float4(as_type<char4>(q.w)) * s);
        }
    }
}

template <bool FP8, typename WT>
inline void mma_tile(device const uchar* W, device const float* S, device const float* X, device float* Y,
                     constant MmaParams& p, uint3 tg, uint tid, threadgroup half* xs, threadgroup WT* ws) {
    const uint r0 = tg.x * MMA_TN, t0 = tg.y * MMA_TM, kb = tg.z * p.klen, ke = kb + p.klen;
    constexpr auto desc = matmul2d_descriptor(MMA_TM, MMA_TN, MMA_KC, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using TX = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TW = tensor<threadgroup WT, dextents<int32_t, 2>, tensor_inline>;
    TX tx0(xs, dextents<int32_t, 2>(MMA_KC, MMA_TM)), tx1(xs + MMA_TM * MMA_KC, dextents<int32_t, 2>(MMA_KC, MMA_TM));
    TW tw0(ws, dextents<int32_t, 2>(MMA_KC, MMA_TN)), tw1(ws + MMA_TN * MMA_KC, dextents<int32_t, 2>(MMA_KC, MMA_TN));
    auto acc = op.template get_destination_cooperative_tensor<TX, TW, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    MmaStage st;
    mma_load<FP8>(st, W, S, X, p, t0, r0, kb, tid);
    mma_store<FP8, WT>(st, xs, ws, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint buf = 0;
    for (uint k0 = kb; k0 < ke; k0 += MMA_KC) {
        const bool more = k0 + MMA_KC < ke;
        if (more) mma_load<FP8>(st, W, S, X, p, t0, r0, k0 + MMA_KC, tid);   // in flight during the tensor op
        if (buf == 0) op.run(tx0, tw0, acc);
        else op.run(tx1, tw1, acc);
        if (more) mma_store<FP8, WT>(st, xs + (buf ^ 1u) * MMA_TM * MMA_KC, ws + (buf ^ 1u) * MMA_TN * MMA_KC, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1u;
    }
    const int ne = int(min(uint(MMA_TN), p.rows - r0)), nm = int(min(uint(MMA_TM), p.n - t0));
    device float* y = Y + ulong(tg.z) * p.n * p.rows + ulong(t0) * p.rows + r0;
    tensor<device float, dextents<int32_t, 2>, tensor_inline> ty(y, dextents<int32_t, 2>(ne, nm), array<int32_t, 2>{1, int(p.rows)});
    acc.store(ty);
}

#define MMA_ARGS                                                                                               \
    device const uchar *W [[buffer(0)]], device const float *S [[buffer(1)]], device const float *X [[buffer(2)]], \
        device float *Y [[buffer(3)]], constant MmaParams &p [[buffer(4)]],                                     \
        uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

kernel void dense_mma_i8(MMA_ARGS) {
    threadgroup half xs[2 * MMA_TM * MMA_KC];
    threadgroup half ws[2 * MMA_TN * MMA_KC];
    mma_tile<false, half>(W, S, X, Y, p, tg, tid, xs, ws);
}

kernel void dense_mma_fp8(MMA_ARGS) {
    threadgroup half xs[2 * MMA_TM * MMA_KC];
    threadgroup bfloat ws[2 * MMA_TN * MMA_KC];
    mma_tile<true, bfloat>(W, S, X, Y, p, tg, tid, xs, ws);
}

kernel void dense_mma_reduce4(device const float4* P [[buffer(0)]], device float4* Y [[buffer(1)]],
                              constant MmaReduceParams& q [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= q.count) return;
    float4 a = P[i];
    for (uint s = 1; s < q.splits; ++s) a += P[ulong(s) * q.count + i];
    Y[i] = a;
}

kernel void dense_mma_reduce(device const float* P [[buffer(0)]], device float* Y [[buffer(1)]],
                             constant MmaReduceParams& q [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= q.count) return;
    float a = P[i];
    for (uint s = 1; s < q.splits; ++s) a += P[ulong(s) * q.count + i];
    Y[i] = a;
}
