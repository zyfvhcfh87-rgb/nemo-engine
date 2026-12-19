// DSA sparse-attention kernels for Mistral 5 Nano (ML5 schema). Synthetic-data tested;
// semantics and fork citations in REPORT-dsa.md, numpy oracle in dsa_ref.py.
//
// Layouts (all row-major, little-endian):
//   main KV cache   the "DSA main KV contract" of src/core/kvcache.hpp (two planes, K and V,
//                   one buffer each, row of token p at byte p * PLANE_ROW; row codec =
//                   src/core/cpu_ops.cpp kv_plane_encode / kv_plane_decode, row size =
//                   DsaDims::kv_plane_row_bytes()). Kernels index rows from 0: the engine binds
//                   each plane at the sequence slot's byte offset. Not redefined here.
//                   Quantization: one power-of-two scale per GROUP values, e4m3 RNE, saturating.
//   indexer K cache codes [N, 128] e4m3 + scales [N] fp32 (the fork packs the same 132
//                   bytes/token per 64-token page; flat arrays here).
//   q (main)        [T, 16, 256] fp32        indexer q [T, 4, 128] fp32, weights [T, 4]
//   scores scratch  [C, ld] fp32 for a query chunk; idx [C, K] int32 ascending, -1 padded.
//
// Kernels (threadgroup mapping):
//   dsa_kv_append            grid T, 128 thr: simdgroup g = (K|V plane, group 0|1), lane = 4 values.
//   dsa_indexer_k_append     grid T, 32 thr: one simdgroup per token (LayerNorm + bf16 + fp8).
//   dsa_indexer_scores_q{1,8} grid (ceil(nkeys/256), ceil(C/QB)), 256 thr: thread = one key,
//                            QB queries' fp8 q (quantized in-kernel) in threadgroup memory.
//   dsa_indexer_scores_mma   grid (ceil(nkeys/kpt), ceil(C/16)), 128 thr: the same scores, bit for
//                            bit, with q8 . k8 on simdgroup matrices (16 queries x 32-key tiles).
//   dsa_topk                 grid C, 1024 thr: one threadgroup per query row; 4-pass 8-bit
//                            radix select for the k-th key, then ordered emission.
//   dsa_topk_mt_*            grid (nseg, C), 256 thr: the same selection with one threadgroup per
//                            row segment (radix 11/11/10 bits over device histograms, 6 dispatches).
//   dsa_sparse_mqa           grid (nsplit, T), 512 thr: simdgroup = query head (16), lane =
//                            8 of 256 dims; online softmax over the split's selected keys,
//                            K/V decoded from fp8 on the fly. dense=1: implicit idx j = j.
//   dsa_mqa_merge            grid (16, T), 256 thr: log-sum-exp combine of nsplit partials (empty
//                            splits, lse = -inf, are skipped; their o_part is never written).
//   dsa_fp8_encode/decode, dsa_pow2_scale: elementwise test hooks for the helpers.

#include <metal_stdlib>
using namespace metal;

constant constexpr uint HQ = 16, D = 256, HI = 4, DI = 128, GROUP = 128;
// Bytes per token in one KV plane (K or V): D e4m3 codes, then D/GROUP fp32 scales (group g at
// byte D + 4g). == DsaDims::kv_plane_row_bytes() (src/core/cpu_ops.hpp) = 264. Multiple of 8, so
// float2 scale loads and uint code loads at row base are aligned.
constant constexpr uint PLANE_ROW = D + 4 * (D / GROUP);

// ------------------------------------------------------------------ fp8 e4m3fn helpers
// decode: exact, branch-free on the exponent field; e == 0 is the subnormal m * 2^-9.
inline float fp8_decode(uint b) {
    const uint e = (b >> 3) & 15u, m = b & 7u;
    const float mag = e == 0u ? float(m) * 0x1p-9f : as_type<float>(((e + 120u) << 23) | (m << 20));
    return as_type<float>(as_type<uint>(mag) | ((b & 0x80u) << 24));
}

// encode: round-to-nearest-even, saturating to +-448 (the fork clamps before the cast).
inline uint fp8_encode(float x) {
    const uint s = (as_type<uint>(x) >> 24) & 0x80u;
    const float a = min(fabs(x), 448.0f);
    if (a < 0x1p-6f) return uint(rint(a * 512.0f)) | s;              // subnormal (8 -> 0x08 ok)
    uint u = as_type<uint>(a);
    u = (u + 0x7FFFFu + ((u >> 20) & 1u)) & ~0xFFFFFu;                // RNE 23 -> 3 mantissa bits
    return ((((u >> 23) - 120u) << 3) | ((u >> 20) & 7u)) | s;
}

// fork: s = fp32(amax / 448) rounded up to a power of two. Evaluated exactly from the bits
// of amax (amax/448 = (1.f / 1.75) * 2^(E-8)): s = 2^(E-8) if 1.f <= 1.75 else 2^(E-7).
// This equals the bit trick applied to a correctly rounded division (see REPORT-dsa.md).
inline float pow2_scale(float amax, float floor_) {
    amax = max(amax, floor_);
    if (!(amax > 0.0f)) return 0.0f;
    const uint b = as_type<uint>(amax);
    const int se = int(b >> 23) - 8 + ((b & 0x7FFFFFu) > 0x600000u ? 1 : 0);
    if (se >= 1) return as_type<float>(uint(se) << 23);
    const float s = amax / 448.0f;                                    // tiny amax: fork formula
    return as_type<float>((as_type<uint>(s) + 0x7FFFFFu) & 0x7F800000u);
}

inline float pow2_inv(float s) {                                     // exact 1/s for s = 2^n
    if (s == 0.0f) return 0.0f;
    const int e = int(as_type<uint>(s) >> 23);
    return (e >= 1 && e <= 253) ? as_type<float>(uint(254 - e) << 23) : 1.0f / s;
}

inline uint fp8_pack4(float4 y) {
    return fp8_encode(y.x) | (fp8_encode(y.y) << 8) | (fp8_encode(y.z) << 16) | (fp8_encode(y.w) << 24);
}

inline float bf16_round(float x) {
    const uint u = as_type<uint>(x);
    return as_type<float>((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}

inline float max4abs(float4 x) { return max(max(fabs(x.x), fabs(x.y)), max(fabs(x.z), fabs(x.w))); }

// ------------------------------------------------------------------ (c) KV append (fp8)
struct KVAppendParams { uint T; uint pos0; float amax_floor; };

kernel void dsa_kv_append(device const float* k [[buffer(0)]],
                          device const float* v [[buffer(1)]],
                          device uchar* kcache [[buffer(2)]],
                          device uchar* vcache [[buffer(3)]],
                          constant KVAppendParams& p [[buffer(4)]],
                          uint t [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    if (t >= p.T) return;
    const uint part = sg >> 1, g = sg & 1u;                           // part 0 = K, 1 = V
    const float4 x = *(device const float4*)((part ? v : k) + t * D + g * GROUP + lane * 4);
    const float s = pow2_scale(simd_max(max4abs(x)), p.amax_floor);
    const float qs = pow2_inv(s);
    device uchar* row = (part ? vcache : kcache) + ulong(p.pos0 + t) * PLANE_ROW;
    *(device uint*)(row + g * GROUP + lane * 4) = fp8_pack4(clamp(x * qs, -448.0f, 448.0f));
    if (lane == 0) *(device float*)(row + D + 4 * g) = s;
}

struct IKAppendParams { uint T; uint pos0; float eps; float amax_floor; uint bf16; uint norm; };

kernel void dsa_indexer_k_append(device const float* k [[buffer(0)]],
                                 device const float* ln_w [[buffer(1)]],
                                 device const float* ln_b [[buffer(2)]],
                                 device uchar* kc [[buffer(3)]],
                                 device float* ks [[buffer(4)]],
                                 constant IKAppendParams& p [[buffer(5)]],
                                 uint t [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    if (t >= p.T) return;
    float4 x = *(device const float4*)(k + t * DI + lane * 4);
    if (p.norm) {
        const float mean = simd_sum(x.x + x.y + x.z + x.w) / float(DI);
        const float4 d = x - mean;
        const float var = simd_sum(dot(d, d)) / float(DI);
        const float rstd = 1.0f / sqrt(var + p.eps);
        x = d * rstd * *(device const float4*)(ln_w + lane * 4) + *(device const float4*)(ln_b + lane * 4);
    }
    if (p.bf16) x = float4(bf16_round(x.x), bf16_round(x.y), bf16_round(x.z), bf16_round(x.w));
    const float s = pow2_scale(simd_max(max4abs(x)), p.amax_floor);
    const uint pos = p.pos0 + t;
    *(device uint*)(kc + ulong(pos) * DI + lane * 4) = fp8_pack4(clamp(x * pow2_inv(s), -448.0f, 448.0f));
    if (lane == 0) ks[pos] = s;
}

// ------------------------------------------------------------------ (a) indexer scores
// Query c of the chunk sits at absolute position pos0 + c and sees keys s <= pos0 + c.
// scores[c, s] = sum_h w'[c,h] * relu(q8[c,h] . k8[s] * kscale[s]); -inf for s > pos0 + c.
struct ScoreParams { uint C; uint pos0; uint nkeys; uint ld; float weights_scale; float q_amax_floor; };

template <uint QB>
kernel void dsa_indexer_scores(device const float* q [[buffer(0)]],
                               device const float* w [[buffer(1)]],
                               device const uchar* kc [[buffer(2)]],
                               device const float* ks [[buffer(3)]],
                               device float* scores [[buffer(4)]],
                               constant ScoreParams& p [[buffer(5)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float qf[QB][HI][DI];
    threadgroup float wq[QB][HI];
    const uint c0 = tg.y * QB;
    // fused q quantization: per (query, head) pow2 scale, e4m3 values kept unscaled,
    // the scale folded into the head weight (fork _fused_indexer_q_quant_scale_kernel).
    for (uint r = sg; r < QB * HI; r += 8) {
        const uint qi = r / HI, h = r % HI, c = c0 + qi;
        float4 x = c < p.C ? *(device const float4*)(q + (c * HI + h) * DI + lane * 4) : float4(0);
        const float s = pow2_scale(simd_max(max4abs(x)), p.q_amax_floor);
        x = clamp(x * pow2_inv(s), -448.0f, 448.0f);
        for (uint j = 0; j < 4; ++j) qf[qi][h][lane * 4 + j] = fp8_decode(fp8_encode(x[j]));
        if (lane == 0) wq[qi][h] = c < p.C ? (w[c * HI + h] * s) * p.weights_scale : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint key = tg.x * 256 + tid;
    if (key >= p.nkeys) return;
    float acc[QB][HI];
    for (uint qi = 0; qi < QB; ++qi)
        for (uint h = 0; h < HI; ++h) acc[qi][h] = 0.0f;
    device const uint4* row = (device const uint4*)(kc + ulong(key) * DI);
    for (uint ch = 0; ch < DI / 16; ++ch) {
        const uint4 raw = row[ch];
        float kf[16];
        for (uint wd = 0; wd < 4; ++wd)
            for (uint bt = 0; bt < 4; ++bt) kf[wd * 4 + bt] = fp8_decode((raw[wd] >> (8 * bt)) & 0xFFu);
        for (uint qi = 0; qi < QB; ++qi)
            for (uint h = 0; h < HI; ++h) {
                float a = acc[qi][h];
                for (uint d = 0; d < 16; ++d) a = fma(kf[d], qf[qi][h][ch * 16 + d], a);
                acc[qi][h] = a;
            }
    }
    const float ksc = ks[key];
    for (uint qi = 0; qi < QB; ++qi) {
        const uint c = c0 + qi;
        if (c >= p.C) break;
        float l = -INFINITY;
        if (key <= p.pos0 + c) {
            l = 0.0f;
            for (uint h = 0; h < HI; ++h) l += max(acc[qi][h] * ksc, 0.0f) * wq[qi][h];
        }
        scores[ulong(c) * p.ld + key] = l;
    }
}

template [[host_name("dsa_indexer_scores_q1")]] kernel void dsa_indexer_scores<1>(
    device const float*, device const float*, device const uchar*, device const float*,
    device float*, constant ScoreParams&, uint2, uint, uint, uint);
template [[host_name("dsa_indexer_scores_q8")]] kernel void dsa_indexer_scores<8>(
    device const float*, device const float*, device const uchar*, device const float*,
    device float*, constant ScoreParams&, uint2, uint, uint, uint);

// Same contract and the same bits as dsa_indexer_scores_q{1,8}, with q8 . k8 on simdgroup
// matrices (perf-dsa-indexer round, REPORT-perf-dsa-indexer.md). Grid (ceil(nkeys / kpt),
// ceil(C / SM_Q)), 128 threads = 4 simdgroups; kpt (keys per threadgroup, a multiple of SM_KT)
// is the host's choice -- it amortizes the q prologue and never changes a result.
//   prologue  the scalar kernel's q quantization, verbatim (same pow2 scale, same fp8 values,
//             same folded head weight w'), for SM_Q queries; q8 values stored as fp16 (every
//             e4m3 value, subnormals included, is an fp16 normal: exact).
//   per tile of SM_KT keys: all threads decode the keys' e4m3 codes into a [key][dim] fp16 tile
//             as value * 2^-8 (the attention kernels' exact shift decode; e4m3 subnormals become
//             fp16 subnormals); simdgroup s owns rows 16s..16s+15 of the [query*4 + head] x 128
//             Q matrix (fragments in registers) and computes acc[row][key] = Q . K^T with
//             simdgroup_multiply_accumulate over the 16 dim blocks IN ORDER, fp32 accumulate.
//             Every product (e4m3 x e4m3 x 2^-8) is exact in fp32 and every nonzero partial sum is
//             a multiple of 2^-26 (no fp32 subnormals), so acc * 256 is exactly the unshifted sum;
//             and it equals the scalar kernel's fma chain over d = 0..127 exactly when the
//             hardware's 8x8x8 step accumulates each element as a sequential fma chain over its
//             8 terms. That is what Apple's simdgroup matrices do on the device tested (M5 Max) --
//             and the backend never assumes it: it routes here only after an init probe found this
//             kernel bitwise equal to dsa_indexer_scores_q8 on adversarial inputs
//             (BackendOptions::dsa_scores_mma; tests/test_dsa.py and test_longctx re-check).
//   epilogue  the scalar kernel's relu . kscale . w' sum over heads 0..3 and the causal -inf,
//             verbatim (on acc * 256), one thread per (query, key).
// 4 e4m3 codes (little-endian in q) -> 4 fp16 holding value * 2^-8, exactly (fp8_to_half_div256
// on two codes per 32-bit op).
inline half4 fp8x4_to_half4_div256(uint q) {
    const uint h0 = ((q & 0x80u) << 8) | ((q & 0x7Fu) << 7) | ((q & 0x8000u) << 16) | ((q & 0x7F00u) << 15);
    const uint r = q >> 16;
    const uint h1 = ((r & 0x80u) << 8) | ((r & 0x7Fu) << 7) | ((r & 0x8000u) << 16) | ((r & 0x7F00u) << 15);
    return half4(as_type<half2>(h0), as_type<half2>(h1));
}

struct ScoreMmaParams { uint C; uint pos0; uint nkeys; uint ld; float weights_scale; float q_amax_floor; uint kpt; uint pad; };
constant constexpr uint SM_Q = 16;               // queries per threadgroup (64 Q rows)
constant constexpr uint SM_KT = 32;              // keys per tile
constant constexpr uint SM_KS = DI + 8;          // padded K tile row stride (halfs)
constant constexpr uint SM_ROWS = SM_Q * HI;     // 64

kernel void dsa_indexer_scores_mma(device const float* q [[buffer(0)]],
                                   device const float* w [[buffer(1)]],
                                   device const uchar* kc [[buffer(2)]],
                                   device const float* ks [[buffer(3)]],
                                   device float* scores [[buffer(4)]],
                                   constant ScoreMmaParams& p [[buffer(5)]],
                                   uint2 tg [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    // qs (prologue only) aliases the K tile + acc tile of the main loop.
    constexpr uint KT_H = SM_KT * SM_KS, ST_F = SM_ROWS * SM_KT;
    constexpr uint SMEM_H = SM_ROWS * DI > KT_H + 2 * ST_F ? SM_ROWS * DI : KT_H + 2 * ST_F;
    threadgroup half smem[SMEM_H];
    threadgroup half* qs = smem;                                      // [64][128]
    threadgroup half* kt = smem;                                      // [SM_KT][SM_KS]
    threadgroup float* st = (threadgroup float*)(smem + KT_H);        // [64][SM_KT]
    threadgroup float wq[SM_Q][HI];
    threadgroup float ksc[SM_KT];
    const uint c0 = tg.y * SM_Q, k0 = tg.x * p.kpt;
    if (k0 >= p.nkeys) return;                                        // uniform per threadgroup

    // ---- prologue: == dsa_indexer_scores' q quantization (4 simdgroups instead of 8)
    for (uint r = sg; r < SM_ROWS; r += 4) {
        const uint qi = r / HI, h = r % HI, c = c0 + qi;
        float4 x = c < p.C ? *(device const float4*)(q + (c * HI + h) * DI + lane * 4) : float4(0);
        const float s = pow2_scale(simd_max(max4abs(x)), p.q_amax_floor);
        x = clamp(x * pow2_inv(s), -448.0f, 448.0f);
        for (uint j = 0; j < 4; ++j) qs[r * DI + lane * 4 + j] = half(fp8_decode(fp8_encode(x[j])));
        if (lane == 0) wq[qi][h] = c < p.C ? (w[c * HI + h] * s) * p.weights_scale : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 Qf[2][DI / 8];
    for (uint rb = 0; rb < 2; ++rb)
        for (uint kk = 0; kk < DI / 8; ++kk) simdgroup_load(Qf[rb][kk], qs + (16 * sg + 8 * rb) * DI + 8 * kk, DI);
    threadgroup_barrier(mem_flags::mem_threadgroup);                  // qs is overwritten below

    const uint kend = min(k0 + p.kpt, p.nkeys);
    for (uint kb0 = k0; kb0 < kend; kb0 += SM_KT) {
        // ---- decode the tile: thread = (key tid / 4, 32-dim quarter tid % 4); 0 past nkeys
        {
            const uint j = tid >> 2, part = tid & 3u, key = kb0 + j;
            uint4 r0 = uint4(0u), r1 = uint4(0u);
            if (key < p.nkeys) {
                device const uint4* row = (device const uint4*)(kc + ulong(key) * DI) + 2 * part;
                r0 = row[0];
                r1 = row[1];
            }
            threadgroup half4* kd = (threadgroup half4*)(kt + j * SM_KS + 32 * part);   // 16-B aligned
            for (uint wd = 0; wd < 4; ++wd) {
                kd[wd] = fp8x4_to_half4_div256(r0[wd]);
                kd[4 + wd] = fp8x4_to_half4_div256(r1[wd]);
            }
            if (tid < SM_KT) ksc[tid] = kb0 + tid < p.nkeys ? ks[kb0 + tid] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // ---- acc[row][key] = sum_d Q[row][d] K[key][d], d blocks in order
        simdgroup_float8x8 acc[2][SM_KT / 8];
        for (uint rb = 0; rb < 2; ++rb)
            for (uint kb = 0; kb < SM_KT / 8; ++kb) acc[rb][kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kk = 0; kk < DI / 8; ++kk)
            for (uint kb = 0; kb < SM_KT / 8; ++kb) {
                simdgroup_half8x8 b;
                simdgroup_load(b, kt + (8 * kb) * SM_KS + 8 * kk, SM_KS, ulong2(0, 0), true);
                for (uint rb = 0; rb < 2; ++rb) simdgroup_multiply_accumulate(acc[rb][kb], Qf[rb][kk], b, acc[rb][kb]);
            }
        for (uint rb = 0; rb < 2; ++rb)
            for (uint kb = 0; kb < SM_KT / 8; ++kb)
                simdgroup_store(acc[rb][kb], st + (16 * sg + 8 * rb) * SM_KT + 8 * kb, SM_KT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // ---- epilogue: == dsa_indexer_scores' per-query loop; thread = (key lane, queries 4sg..4sg+3)
        {
            const uint key = kb0 + lane;
            if (key < kend) {
                const float kscv = ksc[lane];
                for (uint qq = 0; qq < SM_Q / 4; ++qq) {
                    const uint qi = 4 * sg + qq, c = c0 + qi;
                    if (c >= p.C) break;
                    float l = -INFINITY;
                    if (key <= p.pos0 + c) {
                        l = 0.0f;
                        for (uint h = 0; h < HI; ++h) l += max((st[(qi * HI + h) * SM_KT + lane] * 256.0f) * kscv, 0.0f) * wq[qi][h];
                    }
                    scores[ulong(c) * p.ld + key] = l;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ------------------------------------------------------------------ (a) top-k selection
// Row c has n = pos0 + c + 1 visible scores. n <= K: select 0..n-1. Else exact top-K by
// score with ties at the K-th value resolved to the LOWER positions; output ascending.
// Scores map to order-preserving uint keys (+-0 merged; +NaN above +inf).
struct TopkParams { uint C; uint pos0; uint ld; uint K; };

inline uint score_key(float f) {
    if (f == 0.0f) f = 0.0f;                                          // -0.0 == +0.0
    const uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

kernel void dsa_topk(device const float* scores [[buffer(0)]],
                     device int* idx [[buffer(1)]],
                     constant TopkParams& p [[buffer(2)]],
                     uint c [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NT = 1024, NSG = 32;
    threadgroup atomic_uint hist[256];
    threadgroup uint sh[2];
    threadgroup uint sg_gt[NSG], sg_eq[NSG], sg_take[NSG], sg_off[NSG];
    if (c >= p.C) return;
    const uint n = p.pos0 + c + 1, K = p.K;
    device const float* row = scores + ulong(c) * p.ld;
    device int* out = idx + ulong(c) * K;
    if (n <= K) {
        for (uint j = tid; j < K; j += NT) out[j] = j < n ? int(j) : -1;
        return;
    }

    // ---- radix select: find the K-th largest key Ks and r = how many == Ks to take
    uint prefix = 0, krem = K;
    for (uint pass = 0; pass < 4; ++pass) {
        const uint shift = 24 - 8 * pass;
        const uint himask = pass == 0 ? 0u : (0xFFFFFFFFu << (32 - 8 * pass));
        if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n; i += NT) {
            const uint key = score_key(row[i]);
            if ((key & himask) == prefix)
                atomic_fetch_add_explicit(&hist[(key >> shift) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {                     // lane owns bins 255-8*lane .. 255-8*lane-7 (descending)
            uint cnt[8], lsum = 0;
            for (uint j = 0; j < 8; ++j) {
                cnt[j] = atomic_load_explicit(&hist[255 - (lane * 8 + j)], memory_order_relaxed);
                lsum += cnt[j];
            }
            const uint excl = simd_prefix_exclusive_sum(lsum);
            if (excl < krem && krem <= excl + lsum) {
                uint acc = excl;
                for (uint j = 0; j < 8; ++j) {
                    if (acc + cnt[j] >= krem) { sh[0] = 255 - (lane * 8 + j); sh[1] = acc; break; }
                    acc += cnt[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= sh[0] << shift;
        krem -= sh[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint Ks = prefix, r = krem;                                 // r >= 1

    // ---- ordered emission: simdgroup w owns positions [w*B, (w+1)*B), B multiple of 32
    const uint B = ((n + NSG * 32 - 1) / (NSG * 32)) * 32;
    const uint beg = sg * B, end = min(beg + B, n);
    uint gt = 0, eq = 0;
    for (uint i = beg + lane; i < end; i += 32) {
        const uint key = score_key(row[i]);
        gt += key > Ks;
        eq += key == Ks;
    }
    gt = simd_sum(gt);
    eq = simd_sum(eq);
    if (lane == 0) { sg_gt[sg] = gt; sg_eq[sg] = eq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {                                                    // NSG == 32 == lanes
        const uint e = sg_eq[lane], g = sg_gt[lane];
        const uint eb = simd_prefix_exclusive_sum(e);
        const uint take = eb >= r ? 0u : min(e, r - eb);
        sg_take[lane] = take;
        sg_off[lane] = simd_prefix_exclusive_sum(g + take);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off = sg_off[sg], take = sg_take[sg], eq_seen = 0;
    for (uint i0 = beg; i0 < end; i0 += 32) {
        const uint i = i0 + lane;
        const uint key = i < end ? score_key(row[i]) : 0u;
        const bool valid = i < end;
        const bool is_eq = valid && key == Ks;
        const uint eq_rank = eq_seen + simd_prefix_exclusive_sum(uint(is_eq));
        const bool sel = valid && (key > Ks || (is_eq && eq_rank < take));
        const uint pos = off + simd_prefix_exclusive_sum(uint(sel));
        if (sel) out[pos] = int(i);
        off += simd_sum(uint(sel));
        eq_seen += simd_sum(uint(is_eq));
    }
}

// ------------------------------------------------------------------ (a) multi-threadgroup top-k
// The dsa_topk contract (same keys, same K-th key Ks, same r, same ascending output, ties at
// Ks to the lower positions; perf-dsa-indexer round), with each row cut into segments of
// seg_len positions, one 256-thread threadgroup per (segment, row), in 6 dispatches:
//   dsa_topk_mt_clear        zero the row's 3 device histograms
//   dsa_topk_mt_hist{0,1,2}  radix passes over the key bits 31..21, 20..10, 9..0: every
//                            threadgroup first derives the previous passes' prefix / remaining
//                            rank (one descending scan of the previous histogram; the derived
//                            state of older passes was stored by segment 0's threadgroup of the
//                            previous dispatch), then adds its segment's keys that match the
//                            prefix to the pass's histogram (threadgroup histogram, then one
//                            device atomic per non-empty bin)
//   dsa_topk_mt_count        derives Ks and r; per (segment, slab) the counts of > Ks and == Ks
//                            (slab = one simdgroup's contiguous eighth of the segment)
//   dsa_topk_mt_emit         per slab: offset = (> Ks before it) + min(r, == Ks before it) over all
//                            earlier slabs in position order; then dsa_topk's ordered emission
// Ks and r are the unique K-th largest key and K - #(> Ks): independent of the digit split, so
// the selection is the single-threadgroup kernel's exactly. Rows with n <= K: segment 0 of
// emit writes 0..n-1, -1 padding (the other kernels skip the row).
// state, per row (row_stride uints): H0 [2048] | H1 [2048] | H2 [1024] | DER [8] (prefix /
// krem after pass 0, after pass 1, Ks, r) | SLAB [nseg][8][2] (gt, eq).
struct TopkMtParams { uint C; uint pos0; uint ld; uint K; uint nseg; uint seg_len; uint row_stride; uint pad; };
constant constexpr uint TMT_H0 = 0, TMT_H1 = 2048, TMT_H2 = 4096, TMT_DER = 5120, TMT_SLAB = 5128;
constant constexpr uint TMT_NT = 256;

kernel void dsa_topk_mt_clear(device uint* state [[buffer(0)]],
                              constant TopkMtParams& p [[buffer(1)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const uint i = tg.x * TMT_NT + tid, c = tg.y;
    if (c < p.C && i < TMT_DER) state[ulong(c) * p.row_stride + i] = 0u;
}

// Descending scan of an NB-bin device histogram: the bin b with sum(bins > b) < krem <=
// sum(bins >= b), and sum(bins > b). krem <= the histogram total (the caller's invariant).
template <uint NB>
inline uint2 topk_mt_scan(device const uint* hist, uint krem, uint tid, uint sg, uint lane,
                          threadgroup uint* sg_tot, threadgroup uint* sh) {
    constexpr uint PER = NB / TMT_NT;
    uint cnt[PER], lsum = 0;
    for (uint j = 0; j < PER; ++j) {
        cnt[j] = hist[NB - 1 - (tid * PER + j)];
        lsum += cnt[j];
    }
    const uint in_sg = simd_prefix_exclusive_sum(lsum), tot = simd_sum(lsum);
    if (lane == 0) sg_tot[sg] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint excl = in_sg;
    for (uint s = 0; s < sg; ++s) excl += sg_tot[s];
    if (excl < krem && krem <= excl + lsum) {
        uint acc = excl;
        for (uint j = 0; j < PER; ++j) {
            if (acc + cnt[j] >= krem) { sh[0] = NB - 1 - (tid * PER + j); sh[1] = acc; break; }
            acc += cnt[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint2 r = uint2(sh[0], sh[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

template <uint PASS>
kernel void dsa_topk_mt_hist(device const float* scores [[buffer(0)]],
                             device uint* state [[buffer(1)]],
                             constant TopkMtParams& p [[buffer(2)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NB = PASS == 2 ? 1024 : 2048, SHIFT = PASS == 0 ? 21 : PASS == 1 ? 10 : 0;
    constexpr uint HOFF = PASS == 0 ? TMT_H0 : PASS == 1 ? TMT_H1 : TMT_H2;
    threadgroup atomic_uint lh[NB];
    threadgroup uint sg_tot[TMT_NT / 32], sh[2];
    const uint g = tg.x, c = tg.y;
    if (c >= p.C) return;
    const uint n = p.pos0 + c + 1, beg = g * p.seg_len;
    if (n <= p.K || beg >= n) return;                                 // uniform per threadgroup
    const uint end = min(beg + p.seg_len, n);
    device uint* srow = state + ulong(c) * p.row_stride;
    uint prefix = 0u;
    if (PASS == 1) {
        const uint2 b = topk_mt_scan<2048>(srow + TMT_H0, p.K, tid, sg, lane, sg_tot, sh);
        prefix = b.x;
        if (g == 0 && tid == 0) { srow[TMT_DER + 0] = b.x; srow[TMT_DER + 1] = p.K - b.y; }
    } else if (PASS == 2) {
        const uint p0 = srow[TMT_DER + 0], k0 = srow[TMT_DER + 1];
        const uint2 b = topk_mt_scan<2048>(srow + TMT_H1, k0, tid, sg, lane, sg_tot, sh);
        prefix = (p0 << 11) | b.x;
        if (g == 0 && tid == 0) { srow[TMT_DER + 2] = prefix; srow[TMT_DER + 3] = k0 - b.y; }
    }
    for (uint i = tid; i < NB; i += TMT_NT) atomic_store_explicit(&lh[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float* row = scores + ulong(c) * p.ld;
    for (uint i = beg + tid; i < end; i += TMT_NT) {
        const uint key = score_key(row[i]);
        if (PASS == 0 || (key >> (PASS == 1 ? 21 : 10)) == prefix)
            atomic_fetch_add_explicit(&lh[(key >> SHIFT) & (NB - 1)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device atomic_uint* gh = (device atomic_uint*)(srow + HOFF);
    for (uint i = tid; i < NB; i += TMT_NT) {
        const uint v = atomic_load_explicit(&lh[i], memory_order_relaxed);
        if (v) atomic_fetch_add_explicit(&gh[i], v, memory_order_relaxed);
    }
}

template [[host_name("dsa_topk_mt_hist0")]] kernel void dsa_topk_mt_hist<0>(
    device const float*, device uint*, constant TopkMtParams&, uint2, uint, uint, uint);
template [[host_name("dsa_topk_mt_hist1")]] kernel void dsa_topk_mt_hist<1>(
    device const float*, device uint*, constant TopkMtParams&, uint2, uint, uint, uint);
template [[host_name("dsa_topk_mt_hist2")]] kernel void dsa_topk_mt_hist<2>(
    device const float*, device uint*, constant TopkMtParams&, uint2, uint, uint, uint);

kernel void dsa_topk_mt_count(device const float* scores [[buffer(0)]],
                              device uint* state [[buffer(1)]],
                              constant TopkMtParams& p [[buffer(2)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sg_tot[TMT_NT / 32], sh[2];
    const uint g = tg.x, c = tg.y;
    if (c >= p.C) return;
    const uint n = p.pos0 + c + 1, beg = g * p.seg_len;
    if (n <= p.K || beg >= n) return;
    const uint end = min(beg + p.seg_len, n);
    device uint* srow = state + ulong(c) * p.row_stride;
    const uint p1 = srow[TMT_DER + 2], k1 = srow[TMT_DER + 3];
    const uint2 b = topk_mt_scan<1024>(srow + TMT_H2, k1, tid, sg, lane, sg_tot, sh);
    const uint Ks = (p1 << 10) | b.x;
    if (g == 0 && tid == 0) { srow[TMT_DER + 4] = Ks; srow[TMT_DER + 5] = k1 - b.y; }
    const uint B = p.seg_len / (TMT_NT / 32);                         // slab: multiple of 32
    const uint sb = min(beg + sg * B, end), se = min(sb + B, end);
    device const float* row = scores + ulong(c) * p.ld;
    uint gt = 0, eq = 0;
    for (uint i = sb + lane; i < se; i += 32) {
        const uint key = score_key(row[i]);
        gt += key > Ks;
        eq += key == Ks;
    }
    gt = simd_sum(gt);
    eq = simd_sum(eq);
    if (lane == 0) {
        srow[TMT_SLAB + (g * (TMT_NT / 32) + sg) * 2 + 0] = gt;
        srow[TMT_SLAB + (g * (TMT_NT / 32) + sg) * 2 + 1] = eq;
    }
}

kernel void dsa_topk_mt_emit(device const float* scores [[buffer(0)]],
                             device int* idx [[buffer(1)]],
                             device const uint* state [[buffer(2)]],
                             constant TopkMtParams& p [[buffer(3)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NSG = TMT_NT / 32;
    threadgroup uint red_gt[NSG], red_eq[NSG], slab_gt[NSG], slab_eq[NSG];
    const uint g = tg.x, c = tg.y;
    if (c >= p.C) return;
    const uint n = p.pos0 + c + 1, K = p.K;
    device int* out = idx + ulong(c) * K;
    if (n <= K) {
        if (g == 0)
            for (uint j = tid; j < K; j += TMT_NT) out[j] = j < n ? int(j) : -1;
        return;
    }
    const uint beg = g * p.seg_len;
    if (beg >= n) return;
    const uint end = min(beg + p.seg_len, n);
    device const uint* srow = state + ulong(c) * p.row_stride;
    const uint Ks = srow[TMT_DER + 4], r = srow[TMT_DER + 5];
    // (> Ks) and (== Ks) counts of every slab of the earlier segments
    uint gsum = 0, esum = 0;
    for (uint e = tid; e < g * NSG; e += TMT_NT) {
        gsum += srow[TMT_SLAB + 2 * e];
        esum += srow[TMT_SLAB + 2 * e + 1];
    }
    gsum = simd_sum(gsum);
    esum = simd_sum(esum);
    if (lane == 0) { red_gt[sg] = gsum; red_eq[sg] = esum; }
    if (sg == 0) {                                                    // this segment's slabs, in order
        const uint sgt = lane < NSG ? srow[TMT_SLAB + 2 * (g * NSG + lane)] : 0u;
        const uint seq = lane < NSG ? srow[TMT_SLAB + 2 * (g * NSG + lane) + 1] : 0u;
        const uint bgt = simd_prefix_exclusive_sum(sgt), beq = simd_prefix_exclusive_sum(seq);
        if (lane < NSG) { slab_gt[lane] = bgt; slab_eq[lane] = beq; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gt0 = 0, eq0 = 0;
    for (uint s = 0; s < NSG; ++s) { gt0 += red_gt[s]; eq0 += red_eq[s]; }
    const uint eq_before = eq0 + slab_eq[sg], gt_before = gt0 + slab_gt[sg];
    const uint take_before = min(r, eq_before);
    const uint my_eq = srow[TMT_SLAB + 2 * (g * NSG + sg) + 1];
    const uint take = min(my_eq, r - take_before);
    uint off = gt_before + take_before, eq_seen = 0;
    const uint B = p.seg_len / NSG;
    const uint sb = min(beg + sg * B, end), se = min(sb + B, end);
    device const float* row = scores + ulong(c) * p.ld;
    for (uint i0 = sb; i0 < se; i0 += 32) {                           // == dsa_topk's emission
        const uint i = i0 + lane;
        const bool valid = i < se;
        const uint key = valid ? score_key(row[i]) : 0u;
        const bool is_eq = valid && key == Ks;
        const uint eq_rank = eq_seen + simd_prefix_exclusive_sum(uint(is_eq));
        const bool sel = valid && (key > Ks || (is_eq && eq_rank < take));
        const uint pos = off + simd_prefix_exclusive_sum(uint(sel));
        if (sel) out[pos] = int(i);
        off += simd_sum(uint(sel));
        eq_seen += simd_sum(uint(is_eq));
    }
}

// ------------------------------------------------------------------ (b) sparse MQA
// Query t (absolute pos0 + t) attends over its selected keys (idx row, -1 padded; entries
// < 0 or > pos0+t are skipped) or, dense = 1, over all keys 0..pos0+t in order. Split
// `split` takes slots [split*ch, (split+1)*ch). Writes the split's normalized output and
// its log2-sum-exp; with nsplit == 1 that IS the final output.
//
// Split width ch (mqa_chunk, mqa round): a function of the query's own slot count n and of
// nsplit / split_keys / split_min only -- never of T or pos0 -- so a query's arithmetic does
// not depend on the chunk it is computed in (the engine picks all three from topk alone).
//   n <= split_min  ch = n: split 0 holds every slot, the other splits are empty. Split 0's
//                   output is then exactly the nsplit == 1 kernel's, and dsa_mqa_merge of one
//                   non-empty split returns it bit for bit.
//   otherwise       ch = max(ceil(n / nsplit), split_keys); split_keys = split_min = 0 is the
//                   plain ceil(n / nsplit).
struct MQAParams { uint T; uint pos0; uint K; uint nsplit; uint dense; float sm_scale_log2; uint split_keys; uint split_min; };

inline uint mqa_chunk(uint n, uint nsplit, uint split_keys, uint split_min) {
    if (n <= split_min || nsplit <= 1u) return max(n, 1u);
    return max((n + nsplit - 1u) / nsplit, max(split_keys, 1u));
}

// e4m3 byte -> fp16 holding value * 2^-8, exactly (fp16 has e4m3's 3 mantissa bits and
// covers its subnormals: m * 2^-9 * 2^-8 = m * 2^-17 is an fp16 subnormal). The 2^8 is
// folded into the per-group scale. One shift/mask/or per element.
inline half fp8_to_half_div256(uint b) {
    return as_type<half>(ushort(((b & 0x80u) << 8) | ((b & 0x7Fu) << 7)));
}

// Tiled: per tile of 16 selected keys the whole threadgroup decodes K (transposed, [dim][key])
// and V ([key][dim]) once into threadgroup memory as fp16. Simdgroup h = query head; lane l
// scores key (l & 15) over dims [128*(l>>4), +128) -- exactly one fp8 scale group -- using q
// broadcast by simd_shuffle from the lanes that hold it; the two halves are joined with one
// shuffle_xor. Online softmax per tile; P.V with lane = 8 output dims. 2 barriers / tile.
constant constexpr uint TK = 16;

inline int slot_pos(uint j, uint j1, uint tabs, bool dense, device const int* irow) {
    if (j >= j1) return -1;
    const int ps = dense ? int(j) : irow[j];
    return ps > int(tabs) ? -1 : ps;
}

kernel void dsa_sparse_mqa(device const float* q [[buffer(0)]],
                           device const uchar* kcache [[buffer(1)]],
                           device const uchar* vcache [[buffer(2)]],
                           device const int* idx [[buffer(3)]],
                           device float* o_part [[buffer(4)]],
                           device float* lse_part [[buffer(5)]],
                           constant MQAParams& p [[buffer(6)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint h [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half Kt[D * TK + TK];      // [dim][key]; dims >= 128 shifted by TK (banks)
    threadgroup half Vs[TK * D];           // [key][dim]
    const uint split = tg.x, t = tg.y;
    if (t >= p.T) return;
    const uint tabs = p.pos0 + t;
    const bool dense = p.dense != 0;
    const uint n = dense ? tabs + 1 : min(p.K, tabs + 1);
    const uint ch = mqa_chunk(n, p.nsplit, p.split_keys, p.split_min);
    const uint j0 = uint(min(ulong(split) * ch, ulong(n))), j1 = j0 + min(ch, n - j0);
    device const int* irow = idx + ulong(t) * p.K;
    if (j0 == j1) {                       // empty split (uniform per threadgroup; never split 0): only
        if (tid < HQ) lse_part[(ulong(t) * p.nsplit + split) * HQ + tid] = -INFINITY;   // lse = -inf,
        return;                           // o_part untouched -- dsa_mqa_merge skips it unread
    }

    float qv[8];
    {
        device const float4* qp = (device const float4*)(q + (ulong(t) * HQ + h) * D + lane * 8);
        const float4 a = qp[0], b = qp[1];
        qv[0] = a.x; qv[1] = a.y; qv[2] = a.z; qv[3] = a.w;
        qv[4] = b.x; qv[5] = b.y; qv[6] = b.z; qv[7] = b.w;
    }
    const uint jl = lane & 15u, g = lane >> 4, hi = lane & 16u;
    float m = -INFINITY, l = 0.0f, o[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (uint jt = j0; jt < j1; jt += TK) {
        // ---- cooperative decode of the tile (512 threads, 2 K words + 2 V words each)
        for (uint u = tid; u < TK * (D / 4); u += 512) {
            const uint j = u & (TK - 1), w = u >> 4;                  // K: key-fastest
            const int ps = slot_pos(jt + j, j1, tabs, dense, irow);
            const uint kw = ps >= 0 ? *(device const uint*)(kcache + ulong(ps) * PLANE_ROW + 4 * w) : 0u;
            threadgroup half* kd = Kt + (4 * w) * TK + j + (w >= 32 ? TK : 0);
            for (uint b = 0; b < 4; ++b) kd[b * TK] = fp8_to_half_div256((kw >> (8 * b)) & 0xFFu);
            const uint jv = u >> 6, wv = u & 63u;                     // V: dim-fastest
            const int pv = slot_pos(jt + jv, j1, tabs, dense, irow);
            const uint vw = pv >= 0 ? *(device const uint*)(vcache + ulong(pv) * PLANE_ROW + 4 * wv) : 0u;
            threadgroup half* vd = Vs + jv * D + 4 * wv;
            for (uint b = 0; b < 4; ++b) vd[b] = fp8_to_half_div256((vw >> (8 * b)) & 0xFFu);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- scores: lane (jl, g) = key jl, dims [128g, 128g+128)
        const int ps = slot_pos(jt + jl, j1, tabs, dense, irow);
        float part = 0.0f;
        threadgroup const half* kcol = Kt + (128 * g) * TK + jl + g * TK;
        for (uint dd = 0; dd < 16; ++dd)
            for (uint i = 0; i < 8; ++i)
                part = fma(simd_shuffle(qv[i], ushort(hi | dd)), float(kcol[(8 * dd + i) * TK]), part);
        float ksc = 0.0f, vsc = 0.0f;
        if (ps >= 0) {
            ksc = ((device const float*)(kcache + ulong(ps) * PLANE_ROW + D))[g] * 256.0f;
            vsc = ((device const float*)(vcache + ulong(ps) * PLANE_ROW + D))[g] * 256.0f;
        }
        float s = part * ksc;
        s += simd_shuffle_xor(s, ushort(16));
        const float s2 = ps >= 0 ? s * p.sm_scale_log2 : -INFINITY;
        const float mx = max(m, simd_max(s2));
        if (mx != -INFINITY) {                                        // uniform per simdgroup
            const float alpha = exp2(m - mx);
            const float pj = exp2(s2 - mx);                           // 0 for invalid keys
            l = l * alpha + simd_sum(lane < 16 ? pj : 0.0f);
            for (uint i = 0; i < 8; ++i) o[i] *= alpha;
            m = mx;
            const float pvr = pj * vsc;                               // lane (j, g): p_j * vscale_j,g
            for (uint j = 0; j < TK; ++j) {
                const float wj = simd_shuffle(pvr, ushort(j | hi));
                threadgroup const half4* vr = (threadgroup const half4*)(Vs + j * D + 8 * lane);
                const float4 v0 = float4(vr[0]), v1 = float4(vr[1]);
                o[0] = fma(wj, v0.x, o[0]); o[1] = fma(wj, v0.y, o[1]);
                o[2] = fma(wj, v0.z, o[2]); o[3] = fma(wj, v0.w, o[3]);
                o[4] = fma(wj, v1.x, o[4]); o[5] = fma(wj, v1.y, o[5]);
                o[6] = fma(wj, v1.z, o[6]); o[7] = fma(wj, v1.w, o[7]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const ulong base = (ulong(t) * p.nsplit + split) * HQ + h;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    device float4* op = (device float4*)(o_part + base * D + lane * 8);
    op[0] = float4(o[0], o[1], o[2], o[3]) * inv;
    op[1] = float4(o[4], o[5], o[6], o[7]) * inv;
    if (lane == 0) lse_part[base] = l > 0.0f ? m + log2(l) : -INFINITY;
}

// Same contract as dsa_sparse_mqa, on simdgroup matrices (8x8 MMA, fp32 accumulate).
// 128 threads = 4 simdgroups. Per tile of 16 selected keys:
//   decode   all threads: K, V tiles [key][dim] as fp16 (fp8 * 2^-8, exact) + per-key scales
//   QK       simdgroup (g, r) = (scale group g = dims [128g, +128), head block r = 8 heads):
//            S_g[8r.., 0..16] = Q_g (fp32 fragments kept in registers) . K_g^T (fp16 -> fp32)
//   softmax  lane (head 4*sg + lane/8, keys lane%8 and +8): s = sum_g S_g * kscale_g, online
//            max/sum over 8-lane groups; P_g = p * vscale_g; alpha into a diagonal matrix
//   PV       simdgroup sg owns output dims [64sg, +64) (one scale group): O = diag(alpha) O +
//            P_g . V  (2 k-steps). Final O = diag(1/l) O. No fragment-layout assumptions.
constant constexpr uint TM = 16;            // keys per tile
constant constexpr uint KSTR = D + 8;       // padded tile row stride (halfs)

kernel void dsa_sparse_mqa_mma(device const float* q [[buffer(0)]],
                               device const uchar* kcache [[buffer(1)]],
                               device const uchar* vcache [[buffer(2)]],
                               device const int* idx [[buffer(3)]],
                               device float* o_part [[buffer(4)]],
                               device float* lse_part [[buffer(5)]],
                               constant MQAParams& p [[buffer(6)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half Kt[TM * KSTR];
    threadgroup half Vt[TM * KSTR];
    threadgroup float S[2][HQ * TM];        // per scale group: q . k8 * 2^-8   [head][key]
    threadgroup float P[2][HQ * TM];        // p * vscale_g * 256               [head][key]
    threadgroup float Dg[2][64];            // diag matrices (alpha, then 1/l) per head block
    threadgroup float ksc[TM][2], vsc[TM][2];
    threadgroup int tpos[TM];

    const uint split = tg.x, t = tg.y;
    if (t >= p.T) return;
    const uint tabs = p.pos0 + t;
    const bool dense = p.dense != 0;
    const uint n = dense ? tabs + 1 : min(p.K, tabs + 1);
    const uint ch = mqa_chunk(n, p.nsplit, p.split_keys, p.split_min);
    const uint j0 = uint(min(ulong(split) * ch, ulong(n))), j1 = j0 + min(ch, n - j0);
    device const int* irow = idx + ulong(t) * p.K;
    if (j0 == j1) {                       // empty split (uniform per threadgroup; never split 0): only
        if (tid < HQ) lse_part[(ulong(t) * p.nsplit + split) * HQ + tid] = -INFINITY;   // lse = -inf,
        return;                           // o_part untouched -- dsa_mqa_merge skips it unread
    }

    Dg[tid >> 6][tid & 63] = 0.0f;                                   // 128 threads, 128 entries
    const uint g = sg >> 1, r = sg & 1;                              // QK role; also PV group
    simdgroup_float8x8 Qf[16];
    {
        device const float* qb = q + (ulong(t) * HQ + 8 * r) * D + 128 * g;
        for (uint kk = 0; kk < 16; ++kk) simdgroup_load(Qf[kk], qb + 8 * kk, D);
    }
    simdgroup_float8x8 O[2][8];
    for (uint a = 0; a < 2; ++a)
        for (uint dd = 0; dd < 8; ++dd) O[a][dd] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint hh = 4 * sg + (lane >> 3), jj = lane & 7u;           // softmax role
    float m = -INFINITY, l = 0.0f;

    for (uint jt = j0; jt < j1; jt += TM) {
        if (tid < TM) {
            const int ps = slot_pos(jt + tid, j1, tabs, dense, irow);
            tpos[tid] = ps;
            const float2 ks2 = ps >= 0 ? *(device const float2*)(kcache + ulong(ps) * PLANE_ROW + D) : float2(0);
            const float2 vs2 = ps >= 0 ? *(device const float2*)(vcache + ulong(ps) * PLANE_ROW + D) : float2(0);
            ksc[tid][0] = ks2.x * 256.0f; ksc[tid][1] = ks2.y * 256.0f;
            vsc[tid][0] = vs2.x * 256.0f; vsc[tid][1] = vs2.y * 256.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u = tid; u < TM * (D / 4); u += 128) {
            const uint j = u >> 6, w = u & 63u;
            const int ps = tpos[j];
            uint kw = 0u, vw = 0u;
            if (ps >= 0) {
                kw = *(device const uint*)(kcache + ulong(ps) * PLANE_ROW + 4 * w);
                vw = *(device const uint*)(vcache + ulong(ps) * PLANE_ROW + 4 * w);
            }
            threadgroup half* kd = Kt + j * KSTR + 4 * w;
            threadgroup half* vd = Vt + j * KSTR + 4 * w;
            for (uint b = 0; b < 4; ++b) {
                kd[b] = fp8_to_half_div256((kw >> (8 * b)) & 0xFFu);
                vd[b] = fp8_to_half_div256((vw >> (8 * b)) & 0xFFu);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = 0; c < TM / 8; ++c) {                          // QK
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kk = 0; kk < 16; ++kk) {
                simdgroup_half8x8 bh;
                simdgroup_load(bh, Kt + (8 * c) * KSTR + 128 * g + 8 * kk, KSTR, ulong2(0, 0), true);
                simdgroup_float8x8 bf;
                bf.thread_elements()[0] = float(bh.thread_elements()[0]);
                bf.thread_elements()[1] = float(bh.thread_elements()[1]);
                simdgroup_multiply_accumulate(acc, Qf[kk], bf, acc);
            }
            simdgroup_store(acc, &S[g][(8 * r) * TM + 8 * c], TM);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {                                                             // online softmax
            const int pa = tpos[jj], pb = tpos[jj + 8];
            const float s0 = pa >= 0 ? (S[0][hh * TM + jj] * ksc[jj][0] + S[1][hh * TM + jj] * ksc[jj][1])
                                       * p.sm_scale_log2 : -INFINITY;
            const float s1 = pb >= 0 ? (S[0][hh * TM + jj + 8] * ksc[jj + 8][0] +
                                        S[1][hh * TM + jj + 8] * ksc[jj + 8][1]) * p.sm_scale_log2 : -INFINITY;
            float tmx = max(s0, s1);
            tmx = max(tmx, simd_shuffle_xor(tmx, ushort(1)));
            tmx = max(tmx, simd_shuffle_xor(tmx, ushort(2)));
            tmx = max(tmx, simd_shuffle_xor(tmx, ushort(4)));
            const float mx = max(m, tmx);
            float alpha = 1.0f, p0 = 0.0f, p1 = 0.0f;
            if (mx != -INFINITY) { alpha = exp2(m - mx); p0 = exp2(s0 - mx); p1 = exp2(s1 - mx); }
            float ps = p0 + p1;
            ps += simd_shuffle_xor(ps, ushort(1));
            ps += simd_shuffle_xor(ps, ushort(2));
            ps += simd_shuffle_xor(ps, ushort(4));
            l = l * alpha + ps;
            m = mx;
            P[0][hh * TM + jj] = p0 * vsc[jj][0];
            P[1][hh * TM + jj] = p0 * vsc[jj][1];
            P[0][hh * TM + jj + 8] = p1 * vsc[jj + 8][0];
            P[1][hh * TM + jj + 8] = p1 * vsc[jj + 8][1];
            if (jj == 0) Dg[hh >> 3][(hh & 7u) * 9] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {                                                             // O = diag(alpha) O + P_g V
            simdgroup_float8x8 Da[2], Pf[2][TM / 8];
            for (uint a = 0; a < 2; ++a) {
                simdgroup_load(Da[a], Dg[a], 8);
                for (uint kk = 0; kk < TM / 8; ++kk) simdgroup_load(Pf[a][kk], &P[g][(8 * a) * TM + 8 * kk], TM);
            }
            for (uint dd = 0; dd < 8; ++dd) {
                simdgroup_float8x8 vb[TM / 8];
                for (uint kk = 0; kk < TM / 8; ++kk) {
                    simdgroup_half8x8 vh;
                    simdgroup_load(vh, Vt + (8 * kk) * KSTR + 64 * sg + 8 * dd, KSTR);
                    vb[kk].thread_elements()[0] = float(vh.thread_elements()[0]);
                    vb[kk].thread_elements()[1] = float(vh.thread_elements()[1]);
                }
                for (uint a = 0; a < 2; ++a) {
                    simdgroup_float8x8 tmp;
                    simdgroup_multiply(tmp, Da[a], O[a][dd]);
                    for (uint kk = 0; kk < TM / 8; ++kk) simdgroup_multiply_accumulate(tmp, Pf[a][kk], vb[kk], tmp);
                    O[a][dd] = tmp;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const ulong base = (ulong(t) * p.nsplit + split) * HQ;
    if (jj == 0) {
        Dg[hh >> 3][(hh & 7u) * 9] = l > 0.0f ? 1.0f / l : 0.0f;
        lse_part[base + hh] = l > 0.0f ? m + log2(l) : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint a = 0; a < 2; ++a) {
        simdgroup_float8x8 Da;
        simdgroup_load(Da, Dg[a], 8);
        for (uint dd = 0; dd < 8; ++dd) {
            simdgroup_float8x8 tmp;
            simdgroup_multiply(tmp, Da, O[a][dd]);
            simdgroup_store(tmp, o_part + (base + 8 * a) * D + 64 * sg + 8 * dd, D);
        }
    }
}

// Layout: o_part [T, nsplit, HQ, D], lse_part [T, nsplit, HQ] (the MQA kernels' outputs);
// out [T, HQ, D]. out = sum_s w_s o_s / sum_s w_s, w_s = 2^(lse_s - max lse) in fp32 -- the
// nsplit == 1 normalization regrouped (o_s = O_s / l_s, lse_s = m_s + log2 l_s). Empty splits
// (lse = -inf) are skipped. A split at the maximum gets w = 1 exactly, so with ONE non-empty
// split out == its o_s bit for bit (fma(1, o, 0) / 1): the engine relies on this to make the
// split path's short-context queries identical to the nsplit == 1 kernel.
struct MergeParams { uint T; uint nsplit; };

kernel void dsa_mqa_merge(device const float* o_part [[buffer(0)]],
                          device const float* lse_part [[buffer(1)]],
                          device float* out [[buffer(2)]],
                          constant MergeParams& p [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint d [[thread_index_in_threadgroup]]) {
    const uint h = tg.x, t = tg.y;
    if (t >= p.T) return;
    float M = -INFINITY;
    for (uint s = 0; s < p.nsplit; ++s) M = max(M, lse_part[(ulong(t) * p.nsplit + s) * HQ + h]);
    float num = 0.0f, den = 0.0f;
    if (M != -INFINITY)
        for (uint s = 0; s < p.nsplit; ++s) {
            const ulong b = (ulong(t) * p.nsplit + s) * HQ + h;
            const float ls = lse_part[b];
            if (ls == -INFINITY) continue;                           // empty split: weight 0
            const float ws = ls == M ? 1.0f : exp2(ls - M);
            num = fma(ws, o_part[b * D + d], num);
            den += ws;
        }
    out[(ulong(t) * HQ + h) * D + d] = den > 0.0f ? num / den : 0.0f;
}

// ------------------------------------------------------------------ test hooks
struct NParams { uint n; };

kernel void dsa_fp8_encode(device const float* x [[buffer(0)]], device uchar* y [[buffer(1)]],
                           constant NParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) y[i] = uchar(fp8_encode(x[i]));
}

kernel void dsa_fp8_decode(device const uchar* x [[buffer(0)]], device float* y [[buffer(1)]],
                           constant NParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) y[i] = fp8_decode(x[i]);
}

kernel void dsa_fp8_decode_h(device const uchar* x [[buffer(0)]], device float* y [[buffer(1)]],
                             constant NParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) y[i] = float(fp8_to_half_div256(x[i])) * 256.0f;
}

kernel void dsa_pow2_scale(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                           constant NParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) y[i] = pow2_scale(x[i], 0.0f);
}
