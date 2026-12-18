// Probe v2 kernels (prefill-mma round): MPP matmul2d with half tiles, split-K, double buffering.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct MmaParams { uint rows; uint cols; uint n; uint s_rows; uint s_cols; uint klen; };

#define ARGS                                                                                                  \
    device const uchar *W [[buffer(0)]], device const float *S [[buffer(1)]], device const float *X [[buffer(2)]], \
        device float *Y [[buffer(3)]], constant MmaParams &p [[buffer(4)]],                                    \
        uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

inline half4 i8x4h(uint q, float s) {
    const float4 f = float4(as_type<char4>(q)) * s;
    return half4(f);
}
inline float4 fp8x4(uint q) {   // 4 e4m3 codes -> 4 floats * 2^-8 (backend_kernels.metal)
    const uint h0 = ((q & 0x80u) << 8) | ((q & 0x7fu) << 7) | ((q & 0x8000u) << 16) | ((q & 0x7f00u) << 15);
    const uint r = q >> 16;
    const uint h1 = ((r & 0x80u) << 8) | ((r & 0x7fu) << 7) | ((r & 0x8000u) << 16) | ((r & 0x7f00u) << 15);
    return float4(float2(as_type<half2>(h0)), float2(as_type<half2>(h1)));
}

// Register-staged tile loads: each of the 128 threads holds its share of the next X / W tile.
template <uint TM, uint TN, uint KC>
struct Stage {
    float4 x[TM * KC / 512];               // float4 per thread
    uint4 w[(TN * KC + 2047) / 2048];      // uint4 (16 codes) per thread
    float s[(TN * KC + 2047) / 2048];
};

template <uint TM, uint TN, uint KC, bool FP8>
inline void stage_load(thread Stage<TM, TN, KC>& st, device const uchar* W, device const float* S, device const float* X,
                       constant MmaParams& p, uint t0, uint r0, uint k0, uint tid) {
    const uint bm = p.rows / p.s_rows, bn = p.cols / p.s_cols;
    for (uint j = 0; j < TM * KC / 512; ++j) {
        const uint i = tid + 128 * j, tok = i / (KC / 4), c4 = i % (KC / 4), t = t0 + tok;
        st.x[j] = t < p.n ? *reinterpret_cast<device const float4*>(X + ulong(t) * p.cols + k0 + 4 * c4) : float4(0.0f);
    }
    for (uint j = 0; j < (TN * KC + 2047) / 2048; ++j) {
        const uint i = tid + 128 * j, row = i / (KC / 16), seg = i % (KC / 16), r = r0 + row, c = k0 + 16 * seg;
        if (i >= TN * KC / 16) break;
        if (r < p.rows) {
            st.w[j] = *reinterpret_cast<device const uint4*>(W + ulong(r) * p.cols + c);
            st.s[j] = S[(r / bm) * p.s_cols + c / bn] * (FP8 ? 256.0f : 1.0f);
        } else {
            st.w[j] = uint4(0);
            st.s[j] = 0.0f;
        }
    }
}

template <uint TM, uint TN, uint KC, bool FP8, typename WT, typename XT>
inline void stage_store(thread const Stage<TM, TN, KC>& st, threadgroup XT* xs, threadgroup WT* ws, uint tid) {
    for (uint j = 0; j < TM * KC / 512; ++j) {
        const uint i = tid + 128 * j, tok = i / (KC / 4), c4 = i % (KC / 4);
        *reinterpret_cast<threadgroup vec<XT, 4>*>(xs + tok * KC + 4 * c4) = vec<XT, 4>(st.x[j]);
    }
    for (uint j = 0; j < (TN * KC + 2047) / 2048; ++j) {
        const uint i = tid + 128 * j, row = i / (KC / 16), seg = i % (KC / 16);
        if (i >= TN * KC / 16) break;
        threadgroup WT* d = ws + row * KC + 16 * seg;
        const uint4 q = st.w[j];
        const float s = st.s[j];
        if (FP8) {
            using V4 = vec<WT, 4>;
            reinterpret_cast<threadgroup V4*>(d)[0] = V4(fp8x4(q.x) * s);
            reinterpret_cast<threadgroup V4*>(d)[1] = V4(fp8x4(q.y) * s);
            reinterpret_cast<threadgroup V4*>(d)[2] = V4(fp8x4(q.z) * s);
            reinterpret_cast<threadgroup V4*>(d)[3] = V4(fp8x4(q.w) * s);
        } else {
            using V4 = vec<WT, 4>;
            reinterpret_cast<threadgroup V4*>(d)[0] = V4(float4(as_type<char4>(q.x)) * s);
            reinterpret_cast<threadgroup V4*>(d)[1] = V4(float4(as_type<char4>(q.y)) * s);
            reinterpret_cast<threadgroup V4*>(d)[2] = V4(float4(as_type<char4>(q.z)) * s);
            reinterpret_cast<threadgroup V4*>(d)[3] = V4(float4(as_type<char4>(q.w)) * s);
        }
    }
}

// TG = 4 simdgroups, output tile TM tokens x TN rows, K range [z * klen, (z + 1) * klen).
// Output: Y (+ z * n * rows when split, i.e. partial planes; reduced by mma_reduce).
template <uint TM, uint TN, uint KC, bool FP8, bool DB, typename WT, typename XT = half>
inline void mma_body(ARGS, threadgroup XT* xs, threadgroup WT* ws) {
    const uint r0 = tg.x * TN, t0 = tg.y * TM, kb = tg.z * p.klen, ke = kb + p.klen;
    constexpr auto desc = matmul2d_descriptor(TM, TN, KC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tensor<threadgroup XT, dextents<int32_t, 2>, tensor_inline>(xs, dextents<int32_t, 2>(KC, TM));
    auto tB0 = tensor<threadgroup WT, dextents<int32_t, 2>, tensor_inline>(ws, dextents<int32_t, 2>(KC, TN));
    auto tA1 = tensor<threadgroup XT, dextents<int32_t, 2>, tensor_inline>(xs + TM * KC, dextents<int32_t, 2>(KC, TM));
    auto tB1 = tensor<threadgroup WT, dextents<int32_t, 2>, tensor_inline>(ws + TN * KC, dextents<int32_t, 2>(KC, TN));
    auto ct = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (uint16_t i = 0; i < ct.get_capacity(); ++i)
        if (ct.is_valid_element(i)) ct[i] = 0.0f;
    Stage<TM, TN, KC> st;
    if (!DB) {
        for (uint k0 = kb; k0 < ke; k0 += KC) {
            stage_load<TM, TN, KC, FP8>(st, W, S, X, p, t0, r0, k0, tid);
            stage_store<TM, TN, KC, FP8, WT, XT>(st, xs, ws, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA0, tB0, ct);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        stage_load<TM, TN, KC, FP8>(st, W, S, X, p, t0, r0, kb, tid);
        stage_store<TM, TN, KC, FP8, WT, XT>(st, xs, ws, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint buf = 0;
        for (uint k0 = kb; k0 < ke; k0 += KC) {
            const bool more = k0 + KC < ke;
            if (more) stage_load<TM, TN, KC, FP8>(st, W, S, X, p, t0, r0, k0 + KC, tid);
            if (buf == 0) op.run(tA0, tB0, ct); else op.run(tA1, tB1, ct);
            if (more) stage_store<TM, TN, KC, FP8, WT, XT>(st, xs + (buf ^ 1) * TM * KC, ws + (buf ^ 1) * TN * KC, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }
    const int ne = int(min(TN, p.rows - r0)), nm = int(min(TM, p.n - t0));
    device float* y = Y + ulong(tg.z) * p.n * p.rows + ulong(t0) * p.rows + r0;
    auto tY = tensor<device float, dextents<int32_t, 2>, tensor_inline>(y, dextents<int32_t, 2>(ne, nm), array<int32_t, 2>{1, int(p.rows)});
    ct.store(tY);
}

#define K_I8(NAME, TM, TN, KC, DB)                                          \
    kernel void NAME(ARGS) {                                                \
        threadgroup half xs[(DB ? 2 : 1) * TM * KC];                        \
        threadgroup half ws[(DB ? 2 : 1) * TN * KC];                        \
        mma_body<TM, TN, KC, false, DB, half>(W, S, X, Y, p, tg, tid, xs, ws); \
    }
#define K_F8(NAME, TM, TN, KC, DB, WT)                                      \
    kernel void NAME(ARGS) {                                                \
        threadgroup half xs[(DB ? 2 : 1) * TM * KC];                        \
        threadgroup WT ws[(DB ? 2 : 1) * TN * KC];                          \
        mma_body<TM, TN, KC, true, DB, WT>(W, S, X, Y, p, tg, tid, xs, ws);  \
    }
K_I8(i8_64x64_k32, 64, 64, 32, false)
K_I8(i8_64x64_k32_db, 64, 64, 32, true)
K_I8(i8_64x32_k64, 64, 32, 64, false)
K_I8(i8_64x32_k64_db, 64, 32, 64, true)
K_I8(i8_64x32_k32_db, 64, 32, 32, true)
K_I8(i8_32x64_k64_db, 32, 64, 64, true)
K_I8(i8_64x64_k64_db, 64, 64, 64, true)
K_F8(f8h_64x64_k32_db, 64, 64, 32, true, half)
K_F8(f8b_64x64_k32_db, 64, 64, 32, true, bfloat)
K_F8(f8h_64x32_k64_db, 64, 32, 64, true, half)

struct RedParams { uint count; uint splits; };
kernel void mma_reduce(device const float4* P [[buffer(0)]], device float4* Y [[buffer(1)]], constant RedParams& q [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= q.count) return;
    float4 a = P[i];
    for (uint s = 1; s < q.splits; ++s) a += P[ulong(s) * q.count + i];
    Y[i] = a;
}

kernel void i8x32_64x32_k32_db(ARGS) {
    threadgroup float xs[2 * 64 * 32];
    threadgroup half ws[2 * 32 * 32];
    mma_body<64, 32, 32, false, true, half, float>(W, S, X, Y, p, tg, tid, xs, ws);
}
kernel void i8x32_64x64_k32_db(ARGS) {
    threadgroup float xs[2 * 64 * 32];
    threadgroup half ws[2 * 64 * 32];
    mma_body<64, 64, 32, false, true, half, float>(W, S, X, Y, p, tg, tid, xs, ws);
}
kernel void f8x32_64x64_k32_db(ARGS) {
    threadgroup float xs[2 * 64 * 32];
    threadgroup bfloat ws[2 * 64 * 32];
    mma_body<64, 64, 32, true, true, bfloat, float>(W, S, X, Y, p, tg, tid, xs, ws);
}
kernel void i8_64x32_k32(ARGS) {
    threadgroup half xs[64 * 32];
    threadgroup half ws[32 * 32];
    mma_body<64, 32, 32, false, false, half>(W, S, X, Y, p, tg, tid, xs, ws);
}
