// Probe kernels for tools/mma_probe.mm (prefill-mma round). Y[t, r] = sum_c X[t, c] W[r, c],
// W int8 [R, K] + f32 scale [R, K / 128]; X f32 [n, K]; Y f32 [n, R].
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct DenseParams { uint rows; uint cols; uint n; uint s_rows; uint s_cols; };

#define ARGS                                                                                                  \
    device const char *W [[buffer(0)]], device const float *S [[buffer(1)]], device const float *X [[buffer(2)]], \
        device float *Y [[buffer(3)]], constant DenseParams &p [[buffer(4)]],                                  \
        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                   \
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

// ---- tile loaders (128 threads) -------------------------------------------------------------
// X tile [TM, KC] (tokens >= n read as 0) -> threadgroup T
template <typename T, uint TM, uint KC>
inline void load_x(threadgroup T* xs, device const float* X, constant DenseParams& p, uint t0, uint k0, uint tid) {
    for (uint i = tid; i < TM * KC / 4; i += 128) {
        const uint tok = i / (KC / 4), c4 = i % (KC / 4), t = t0 + tok;
        float4 v = 0.0f;
        if (t < p.n) v = *reinterpret_cast<device const float4*>(X + ulong(t) * p.cols + k0 + 4 * c4);
        threadgroup T* d = xs + tok * KC + 4 * c4;
        d[0] = T(v.x); d[1] = T(v.y); d[2] = T(v.z); d[3] = T(v.w);
    }
}
// W tile [TN, KC] int8 * scale -> threadgroup T (rows >= R read as 0)
template <typename T, uint TN, uint KC>
inline void load_w(threadgroup T* ws, device const char* W, device const float* S, constant DenseParams& p, uint r0,
                   uint k0, uint tid) {
    const uint bm = p.rows / p.s_rows, bn = p.cols / p.s_cols;
    for (uint i = tid; i < TN * KC / 16; i += 128) {
        const uint row = i / (KC / 16), seg = i % (KC / 16), r = r0 + row, c = k0 + 16 * seg;
        threadgroup T* d = ws + row * KC + 16 * seg;
        if (r >= p.rows) {
            for (uint j = 0; j < 16; ++j) d[j] = T(0);
            continue;
        }
        const uint4 q = *reinterpret_cast<device const uint4*>(W + ulong(r) * p.cols + c);
        const float s = S[(r / bm) * p.s_cols + c / bn];
        const char4 a = as_type<char4>(q.x), b = as_type<char4>(q.y), cc = as_type<char4>(q.z), e = as_type<char4>(q.w);
        for (uint j = 0; j < 4; ++j) {
            d[j] = T(float(a[j]) * s);
            d[4 + j] = T(float(b[j]) * s);
            d[8 + j] = T(float(cc[j]) * s);
            d[12 + j] = T(float(e[j]) * s);
        }
    }
}

// ---- simdgroup_matrix kernels: TG 64 tok x 64 rows, 4 SGs (2 x 2), each 32 x 32 --------------
template <typename T, uint KC>
inline void sgm_body(ARGS, threadgroup T* xs, threadgroup T* ws) {
    constexpr uint TM = 64, TN = 64;
    const uint t0 = tg.y * TM, r0 = tg.x * TN;
    const uint sm = (sg / 2) * 32, sn = (sg % 2) * 32;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0; k0 < p.cols; k0 += KC) {
        load_x<T, TM, KC>(xs, X, p, t0, k0, tid);
        load_w<T, TN, KC>(ws, W, S, p, r0, k0, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < KC; kk += 8) {
            simdgroup_matrix<T, 8, 8> a[4], b[4];
            for (uint i = 0; i < 4; ++i) simdgroup_load(a[i], xs + (sm + 8 * i) * KC + kk, KC);
            for (uint j = 0; j < 4; ++j) simdgroup_load(b[j], ws + (sn + 8 * j) * KC + kk, KC, ulong2(0, 0), true);
            for (uint i = 0; i < 4; ++i)
                for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j) {
            const uint t = t0 + sm + 8 * i, r = r0 + sn + 8 * j;
            if (t + 8 <= p.n && r + 8 <= p.rows) simdgroup_store(acc[i][j], Y + ulong(t) * p.rows + r, p.rows);
        }
}

kernel void sgm_f32(ARGS) {
    threadgroup float xs[64 * 32], ws[64 * 32];
    sgm_body<float, 32>(W, S, X, Y, p, tg, tid, sg, lane, xs, ws);
}
kernel void sgm_f16(ARGS) {
    threadgroup half xs[64 * 32], ws[64 * 32];
    sgm_body<half, 32>(W, S, X, Y, p, tg, tid, sg, lane, xs, ws);
}
kernel void sgm_f16_k64(ARGS) {
    threadgroup half xs[64 * 64], ws[64 * 64];
    sgm_body<half, 64>(W, S, X, Y, p, tg, tid, sg, lane, xs, ws);
}

// ---- MPP tensor ops: dequant to threadgroup half, matmul2d multiply_accumulate -------------
template <uint TM, uint TN, uint KC, typename T>
inline void mpp_body(ARGS, threadgroup T* xs, threadgroup T* ws) {
    const uint t0 = tg.y * TM, r0 = tg.x * TN;
    constexpr auto desc = matmul2d_descriptor(TM, TN, KC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline>(xs, dextents<int32_t, 2>(KC, TM));
    auto tB = tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline>(ws, dextents<int32_t, 2>(KC, TN));
    auto ct = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint16_t i = 0; i < ct.get_capacity(); ++i)
        if (ct.is_valid_element(i)) ct[i] = 0.0f;
    for (uint k0 = 0; k0 < p.cols; k0 += KC) {
        load_x<T, TM, KC>(xs, X, p, t0, k0, tid);
        load_w<T, TN, KC>(ws, W, S, p, r0, k0, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int ne = int(min(TN, p.rows - r0)), nm = int(min(TM, p.n - t0));
    auto tY = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Y + ulong(t0) * p.rows + r0, dextents<int32_t, 2>(ne, nm),
                                                                       array<int32_t, 2>{1, int(p.rows)});
    ct.store(tY);
}
kernel void mpp_h_64x64_k32(ARGS) {
    threadgroup half xs[64 * 32], ws[64 * 32];
    mpp_body<64, 64, 32, half>(W, S, X, Y, p, tg, tid, sg, lane, xs, ws);
}
kernel void mpp_h_64x64_k64(ARGS) {
    threadgroup half xs[64 * 64], ws[64 * 64];
    mpp_body<64, 64, 64, half>(W, S, X, Y, p, tg, tid, sg, lane, xs, ws);
}
kernel void mpp_h_64x128_k32(ARGS) {
    threadgroup half xs[64 * 32], ws[128 * 32];
    mpp_body<64, 128, 32, half>(W, S, X, Y, p, tg, tid, sg, lane, xs, ws);
}
kernel void mpp_h_64x32_k64(ARGS) {
    threadgroup half xs[64 * 64], ws[32 * 64];
    mpp_body<64, 32, 64, half>(W, S, X, Y, p, tg, tid, sg, lane, xs, ws);
}
kernel void mpp_h_64x64_k128(ARGS) {
    threadgroup half xs[64 * 128], ws[64 * 128];
    mpp_body<64, 64, 128, half>(W, S, X, Y, p, tg, tid, sg, lane, xs, ws);
}

// ---- MPP: int8 right operand straight from device memory, per-128 scale applied to a per-chunk
// partial product (multiply into tmp, acc += tmp * scale[row]). X half in threadgroup.
template <uint TM, uint TN, typename XT>
inline void mpp_i8dev_body(ARGS, threadgroup XT* xs, threadgroup float* ss) {
    constexpr uint KC = 128;
    const uint t0 = tg.y * TM, r0 = tg.x * TN;
    const int ne = int(min(TN, p.rows - r0));
    constexpr auto desc = matmul2d_descriptor(TM, TN, KC, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup XT, dextents<int32_t, 2>, tensor_inline>(xs, dextents<int32_t, 2>(KC, TM));
    using TBt = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
    TBt tB0((device int8_t*)W + ulong(r0) * p.cols, dextents<int32_t, 2>(KC, ne), array<int32_t, 2>{1, int(p.cols)});
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), TBt, float>();
    auto tmp = op.template get_destination_cooperative_tensor<decltype(tA), TBt, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    const uint nb = p.cols / KC;
    for (uint kb = 0; kb < nb; ++kb) {
        const uint k0 = kb * KC;
        load_x<XT, TM, KC>(xs, X, p, t0, k0, tid);
        for (uint i = tid; i < TN; i += 128) ss[i] = r0 + i < p.rows ? S[ulong(r0 + i) * p.s_cols + kb] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        TBt tB((device int8_t*)W + ulong(r0) * p.cols + k0, dextents<int32_t, 2>(KC, ne), array<int32_t, 2>{1, int(p.cols)});
        op.run(tA, tB, tmp);
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) {
                auto idx = tmp.get_multidimensional_index(i);
                acc[i] = fma(tmp[i], ss[idx[0]], acc[i]);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int nm = int(min(TM, p.n - t0));
    auto tY = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Y + ulong(t0) * p.rows + r0, dextents<int32_t, 2>(ne, nm),
                                                                       array<int32_t, 2>{1, int(p.rows)});
    acc.store(tY);
}
kernel void mpp_i8dev_64x64(ARGS) {
    threadgroup half xs[64 * 128];
    threadgroup float ss[64];
    mpp_i8dev_body<64, 64, half>(W, S, X, Y, p, tg, tid, sg, lane, xs, ss);
}
kernel void mpp_i8dev_64x128(ARGS) {
    threadgroup half xs[64 * 128];
    threadgroup float ss[128];
    mpp_i8dev_body<64, 128, half>(W, S, X, Y, p, tg, tid, sg, lane, xs, ss);
}
