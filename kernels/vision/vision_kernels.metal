// Vision encoder kernels (vision round, REPORT-vision.md): the ops of the Pixtral-style
// image tower that the text model never needed. Each mirrors a src/core/cpu_ops.cpp reference:
//
//   vision_rope_pairs   q / k [n, heads*hd] rotated in place by consecutive pairs with
//                       cs [n, hd/2, 2] = (cos, sin): (x0, x1) -> (x0 c - x1 s, x0 s + x1 c)
//                       ref::rope_pairs -- contract(off): BITWISE the reference
//   vision_silu_mul     out = silu(g) * u (stable sigmoid)            ref::silu (exp: ~1 ulp)
//   vision_gelu_tanh    x = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))   ref::gelu_tanh
//                       (f32 here, double inside the reference: ~1e-7 relative)
//   vision_attn_hd{8,16,32,64,128}
//                       full (bidirectional, unmasked) softmax attention of every query
//                       over every key, one head per threadgroup column:
//                       out[i, h] = sum_j softmax_j(scale * q[i,h] . k[j,h]) v[j,h]
//                       ref::attention_row (sequential f32 dot, double softmax sums there;
//                       here 8x8 simdgroup-matrix products and an f32 online softmax:
//                       ~1e-6 relative, never bitwise).
//
// Flash attention layout. One threadgroup = 4 simdgroups x 8 query rows = ATT_BQ (32)
// queries of one head. The 32 x HD query tile is staged through threadgroup memory into
// registers (HD/8 8x8 tiles per simdgroup); the output accumulator O (8 x HD) also lives in
// registers. Keys / values stream in blocks of ATT_BK (32) rows through ONE threadgroup
// buffer (K block, then V block: 32 KB of threadgroup memory would not hold both at
// HD = 128). Per block and simdgroup:
//   S = Q K^T (8 x 32; K^T tiles via transposed simdgroup_load), stored to threadgroup;
//   online softmax per row (4 lanes per row, 8 keys each, simd_shuffle_xor reductions):
//     m' = max(m, max_j s_j), alpha = exp(m - m'), p_j = exp(s_j - m'), l = l alpha + sum p
//     (keys >= nk get s = -inf -> p = 0; their K/V rows are zero-filled);
//   O = diag(alpha) O + P V (diag(alpha) as an 8x8 matrix product: exact scaling).
// Finally O / l. Never materializes the [nq, nk] score matrix: memory is O(nq * HD).
// Rows >= nq compute on zero queries and are not stored.
#include <metal_stdlib>
using namespace metal;

struct RopeParams { uint n, heads, pairs, has_k; };
struct EltParams { uint count; };
struct AttnParams { uint nq, nk, heads; float scale; };

#pragma METAL fp contract(off)
// grid (ceil(heads*pairs / 64), n) x 64: thread (i = h * pairs + pair, t).
kernel void vision_rope_pairs(device float* q [[buffer(0)]], device float* k [[buffer(1)]],
                              device const float* cs [[buffer(2)]], constant RopeParams& p [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, t = gid.y;
    if (i >= p.heads * p.pairs || t >= p.n) return;
    const uint pr = i % p.pairs;
    const ulong ci = (ulong(t) * p.pairs + pr) * 2;
    const float c = cs[ci], s = cs[ci + 1];
    const ulong o = ulong(t) * (ulong(p.heads) * p.pairs * 2) + 2 * ulong(i);   // h*hd + 2*pair == 2*i
    {
        const float x0 = q[o], x1 = q[o + 1];
        q[o] = x0 * c - x1 * s;
        q[o + 1] = x0 * s + x1 * c;
    }
    if (p.has_k) {
        const float x0 = k[o], x1 = k[o + 1];
        k[o] = x0 * c - x1 * s;
        k[o + 1] = x0 * s + x1 * c;
    }
}

// == ref::silu(g) * u: x * sigmoid(x) with the overflow-free sigmoid, then * u.
kernel void vision_silu_mul(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]],
                            device float* out [[buffer(2)]], constant EltParams& p [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= p.count) return;
    const float x = g[i];
    const float e = precise::exp(-fabs(x));
    const float sg = x >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
    out[i] = (x * sg) * u[i];
}

kernel void vision_gelu_tanh(device float* x [[buffer(0)]], constant EltParams& p [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= p.count) return;
    const float v = x[i];
    const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    x[i] = 0.5f * v * (1.0f + precise::tanh(inner));
}
#pragma METAL fp contract(on)

#define ATT_BQ 32    // queries per threadgroup (4 simdgroups x 8 rows)
#define ATT_BK 32    // keys per block
#define ATT_NT 128   // threads per threadgroup

// rows [r0, r0 + 32) of src (row stride ld floats, head offset ho) -> dst [32][HD]; rows >= nrows zero.
template <uint HD>
inline void attn_stage(device const float* src, threadgroup float* dst, uint r0, uint nrows, ulong ld, ulong ho,
                       uint tid) {
    constexpr uint C4 = HD / 4;
    for (uint e = tid; e < 32 * C4; e += ATT_NT) {
        const uint r = e / C4, c4 = e % C4;
        float4 val = float4(0.0f);
        if (r0 + r < nrows) val = *reinterpret_cast<device const float4*>(src + ulong(r0 + r) * ld + ho + 4 * c4);
        *reinterpret_cast<threadgroup float4*>(dst + r * HD + 4 * c4) = val;
    }
}

template <uint HD>
inline void vision_attn(device const float* q, device const float* k, device const float* v, device float* out,
                        constant AttnParams& p, uint2 tg, uint tid, uint sg, uint lane, threadgroup float* kv,
                        threadgroup float* ps, threadgroup float* dg) {
    constexpr uint DT = HD / 8;
    const uint h = tg.y, q0 = tg.x * ATT_BQ;
    const ulong ld = ulong(p.heads) * HD, ho = ulong(h) * HD;

    attn_stage<HD>(q, kv, q0, p.nq, ld, ho, tid);
    threadgroup float* P = ps + sg * (8 * ATT_BK);   // this simdgroup's 8 x BK scores / probabilities
    threadgroup float* D = dg + sg * 64;             // this simdgroup's diag(alpha)
    for (uint d = lane; d < 64; d += 32) D[d] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 Q[DT], O[DT];
    for (uint d = 0; d < DT; ++d) {
        simdgroup_load(Q[d], kv + (8 * sg) * HD + 8 * d, HD);
        O[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    const uint r = lane / 4, c0 = (lane % 4) * (ATT_BK / 4);   // softmax: row r, keys c0 .. c0 + 7
    float m = -INFINITY, l = 0.0f;

    for (uint j0 = 0; j0 < p.nk; j0 += ATT_BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);   // Q staging / previous V block consumed
        attn_stage<HD>(k, kv, j0, p.nk, ld, ho, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint jt = 0; jt < ATT_BK / 8; ++jt) {
            simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d = 0; d < DT; ++d) {
                simdgroup_float8x8 kt;   // K^T tile: rows = dims 8d.., cols = keys 8jt..
                simdgroup_load(kt, kv + (8 * jt) * HD + 8 * d, HD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s, Q[d], kt, s);
            }
            simdgroup_store(s, P + 8 * jt, ATT_BK);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float sv[ATT_BK / 4];
        float mx = -INFINITY;
        for (uint c = 0; c < ATT_BK / 4; ++c) {
            sv[c] = j0 + c0 + c < p.nk ? P[r * ATT_BK + c0 + c] * p.scale : -INFINITY;
            mx = max(mx, sv[c]);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        const float mn = max(m, mx);                  // finite: key j0 < nk is in every row's block
        const float alpha = precise::exp(m - mn);     // first block: exp(-inf) = 0
        float sum = 0.0f;
        for (uint c = 0; c < ATT_BK / 4; ++c) {
            const float e = precise::exp(sv[c] - mn);
            P[r * ATT_BK + c0 + c] = e;
            sum += e;
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        l = l * alpha + sum;
        m = mn;
        if ((lane & 3u) == 0) D[r * 9] = alpha;
        threadgroup_barrier(mem_flags::mem_threadgroup);   // every simdgroup done with the K block (+ P, D visible)
        attn_stage<HD>(v, kv, j0, p.nk, ld, ho, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 Dm, Pm[ATT_BK / 8];
        simdgroup_load(Dm, D, 8);
        for (uint jt = 0; jt < ATT_BK / 8; ++jt) simdgroup_load(Pm[jt], P + 8 * jt, ATT_BK);
        for (uint d = 0; d < DT; ++d) {
            simdgroup_float8x8 acc;
            simdgroup_multiply(acc, Dm, O[d]);
            for (uint jt = 0; jt < ATT_BK / 8; ++jt) {
                simdgroup_float8x8 vb;   // V tile: rows = keys 8jt.., cols = dims 8d..
                simdgroup_load(vb, kv + (8 * jt) * HD + 8 * d, HD);
                simdgroup_multiply_accumulate(acc, Pm[jt], vb, acc);
            }
            O[d] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);   // last V block consumed: reuse kv for O
    threadgroup float* Ob = kv + (8 * sg) * HD;
    for (uint d = 0; d < DT; ++d) simdgroup_store(O[d], Ob + 8 * d, HD);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = q0 + 8 * sg + r;
    if (row < p.nq)
        for (uint c = lane % 4; c < HD; c += 4) out[ulong(row) * ld + ho + c] = Ob[r * HD + c] / l;
}

#define VISION_ATTN(NAME, HD)                                                                                        \
    kernel void NAME(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],                       \
                     device const float* v [[buffer(2)]], device float* out [[buffer(3)]],                           \
                     constant AttnParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],                \
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],           \
                     uint lane [[thread_index_in_simdgroup]]) {                                                      \
        threadgroup float kv[ATT_BK * HD];                                                                           \
        threadgroup float ps[4 * 8 * ATT_BK];                                                                        \
        threadgroup float dg[4 * 64];                                                                                \
        vision_attn<HD>(q, k, v, out, p, tg, tid, sg, lane, kv, ps, dg);                                             \
    }

VISION_ATTN(vision_attn_hd8, 8)
VISION_ATTN(vision_attn_hd16, 16)
VISION_ATTN(vision_attn_hd32, 32)
VISION_ATTN(vision_attn_hd64, 64)
VISION_ATTN(vision_attn_hd128, 128)
