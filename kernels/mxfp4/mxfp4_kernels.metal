// MXFP4 dequant-on-the-fly matvec for nemo-engine (first, readable version).
//
//   y[n] = sum_k W[n, k] * x[k]          (y = x @ W^T, W is [N, K])
//   W[n, k] = e2m1(nibble(n, k)) * 2^(scale[n, k/32] - 127)
//
// Format references (OCP Microscaling Formats (MX) Specification v1.0):
//   §5 / §5.1 (Table 1) MXFP4 = block of k=32 FP4 E2M1 elements + one E8M0 shared
//                       scale X; decoded value v_i = X * P_i; X = NaN => all v_i NaN.
//   §5.3.3  FP4 E2M1 element: sign | 2-bit exponent (bias 1) | 1-bit mantissa,
//           magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}; no Inf/NaN encodings.
//   §5.4.1  E8M0 scale ("ue8m0"): 8-bit biased exponent, bias 127,
//           X = 2^(s-127), s = 0xFF encodes NaN.
//
// Memory layout (implied by the checkpoint shapes, see mxfp4_ref.py):
//   packed : uint8 [N, K/2]  row-major, two nibbles per byte
//   scales : uint8 [N, K/32] row-major, one E8M0 byte per 32 consecutive elems
//   x      : [K]  float or bfloat
//   y      : [N]  float (fp32 accumulate)
// Nibble order (spec leaves it to the implementation):
//   MXFP4_SPLIT_HALF == 0 (default): byte b holds elem 2b (low nibble) and
//       elem 2b+1 (high nibble)  -- HF / gpt-oss convention.
//   MXFP4_SPLIT_HALF == 1: within each 32-elem block byte j holds elem j (low)
//       and elem j+16 (high)     -- llama.cpp block_mxfp4 convention.
//
// Requirements: K % 32 == 0; packed buffer 4-byte aligned (rows are K/2 bytes,
// a multiple of 16, so each row is too).
//
// Work decomposition: one SIMD-group (32 lanes) per output row; a threadgroup of
// S SIMD-groups handles S consecutive rows (S chosen by the host). Each lane reads
// one 32-bit word (8 fp4 values = 1/4 of a block) per step, so the 32 lanes of a
// SIMD-group read 128 contiguous bytes of the row per iteration (coalesced), then
// the partial sums are reduced with simd_sum.

#include <metal_stdlib>
using namespace metal;

#ifndef MXFP4_SPLIT_HALF
#define MXFP4_SPLIT_HALF 0
#endif

struct MatvecParams {
    uint N;  // rows (output features)
    uint K;  // fp4 elements per row (input features), multiple of 32
};

// E2M1 code -> value (code bits: [3] sign, [2:1] exponent, [0] mantissa).
constant float kE2M1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// E8M0 -> float. s in [1, 254]: build the fp32 bit pattern directly (exponent
// field = s, mantissa 0) which is exactly 2^(s-127). s == 0 is 2^-127, an fp32
// subnormal (GPU arithmetic may flush it to 0; never occurs in real weights).
// s == 0xFF is NaN per spec.
inline float e8m0_to_float(uchar s) {
    uint bits = uint(s) << 23;
    bits = (s == 0xFF) ? as_type<uint>(NAN) : bits;
    bits = (s == 0) ? 0x00400000u : bits;
    return as_type<float>(bits);
}

inline float e2m1(uint word, uint nib) {
    return kE2M1[(word >> (4u * nib)) & 0xFu];
}

// Dot product of the 8 fp4 values packed in `word` with the matching x entries.
// `wi` is the word index within the row (word wi = bytes 4wi .. 4wi+3).
template <typename XT>
inline float dot_word(uint word, uint wi, device const XT* x) {
    float acc = 0.0f;
#if MXFP4_SPLIT_HALF
    // word wi lies in block b = wi/4, quarter q = wi%4: its byte j (j=0..3) is
    // block byte 4q+j -> low nibble = elem 32b+4q+j, high = elem 32b+16+4q+j.
    const uint base = (wi >> 2) * 32u + (wi & 3u) * 4u;
    for (uint j = 0; j < 4; ++j) {
        acc += e2m1(word, 2u * j)      * float(x[base + j]);
        acc += e2m1(word, 2u * j + 1u) * float(x[base + 16u + j]);
    }
#else
    // Little-endian load: nibble i of the word (bits 4i..4i+3) is elem 8wi+i.
    const uint base = wi * 8u;
    for (uint i = 0; i < 8; ++i) {
        acc += e2m1(word, i) * float(x[base + i]);
    }
#endif
    return acc;
}

template <typename XT>
kernel void mxfp4_matvec(device const uint*   packed [[buffer(0)]],
                         device const uchar*  scales [[buffer(1)]],
                         device const XT*     x      [[buffer(2)]],
                         device float*        y      [[buffer(3)]],
                         constant MatvecParams& p    [[buffer(4)]],
                         uint tgid [[threadgroup_position_in_grid]],
                         uint sgid [[simdgroup_index_in_threadgroup]],
                         uint nsg  [[simdgroups_per_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid * nsg + sgid;
    if (row >= p.N) return;  // uniform across the SIMD-group

    const uint words_per_row  = p.K / 8u;   // 8 fp4 values per uint32
    const uint blocks_per_row = p.K / 32u;
    device const uint*  wrow = packed + row * words_per_row;
    device const uchar* srow = scales + row * blocks_per_row;

    float acc = 0.0f;
    for (uint wi = lane; wi < words_per_row; wi += 32u) {
        const float scale = e8m0_to_float(srow[wi >> 2]);  // 4 words per 32-block
        acc += scale * dot_word<XT>(wrow[wi], wi, x);
    }

    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc;
}

template [[host_name("mxfp4_matvec_f32")]]
kernel void mxfp4_matvec<float>(device const uint*, device const uchar*, device const float*,
                                device float*, constant MatvecParams&, uint, uint, uint, uint);

template [[host_name("mxfp4_matvec_bf16")]]
kernel void mxfp4_matvec<bfloat>(device const uint*, device const uchar*, device const bfloat*,
                                 device float*, constant MatvecParams&, uint, uint, uint, uint);

// Batched form (batching round): one dispatch for many expert matvecs. Call c reads its
// weights at byte offsets w / s of ONE weight buffer (the expert arena), x at element
// offset x of X, writes y at element offset y of Y. Grid (ceil(N / (nsg * ROWS)), n_calls).
//
// Experts-kernel round: the per-row arithmetic is still mxfp4_matvec<float>'s expression
// (same lane-strided words in ascending order, same per-word fma sequence, same simd_sum),
// so every y stays BITWISE the per-call kernel / mxfp4_matvec_f32 (tests assert this). What
// changed is the instruction path:
//   * ROWS=2 output rows per simdgroup: the 16 B x load (two float4) is shared by both rows
//     and the two rows give independent fma chains (ILP);
//   * x is loaded as aligned float4 pairs (16 B) instead of 8 scalar loads per word;
//   * the 8 e2m1 codes of a word are decoded with a 2-code-per-byte bit trick (fp16
//     subnormal: the 3 magnitude bits land in the exponent, giving e2m1 * 2^-14 exactly);
//     the 2^14 is folded into the ue8m0 exponent for s in [0,240] (exact exponent shift);
//     s >= 241 (incl. 0xFF NaN) uses the unscaled product + old e8m0 path;
//   * w1-shape loop (K = 768, 3 words/lane) is compile-time unrolled 3, the general loop
//     unrolled 4; explicit fma (bitwise == the old fused mul+add, verified against the
//     pre-change kernel outputs).
struct BatchedMatvecParams { uint N; uint K; uint n_calls; };
struct MatvecCall { ulong w; ulong s; ulong x; ulong y; };

#ifndef MXFP4_BATCH_ROWS
#define MXFP4_BATCH_ROWS 2
#endif
struct GroupedMatvecParams { uint N; uint K; uint n_tiles; };
struct GroupTile { ulong w; ulong s; uint c0; uint n; };
struct CallXY { ulong x; ulong y; };
#ifndef MXFP4_GROUP_TILE
#define MXFP4_GROUP_TILE 8
#endif

#if !MXFP4_SPLIT_HALF
// Two e2m1 codes (one packed byte: low nibble = elem 2b, high = elem 2b+1) -> two floats,
// bit-exact the kE2M1 table entries. The 3 magnitude bits shifted into an fp16 exponent
// give e2m1(code) * 2^-14 (code 1 is the fp16 subnormal 0.5 * 2^-14); the 2^14 is folded
// into the ue8m0 scale (scale2 = 2^(s-113)), so the products are bitwise the old ones.
inline float2 decode_pair_half(uint by) {
    const uint lo = by & 0xFu, hi = by >> 4;
    const uint lb = ((lo & 8u) << 12) | ((lo & 7u) << 9);
    const uint hb = ((hi & 8u) << 12) | ((hi & 7u) << 9);
    const half2 h2 = as_type<half2>(lb | (hb << 16));
    return float2(h2);
}

inline void decode_word8(uint word, thread float* v) {
    #pragma unroll
    for (uint b = 0; b < 4u; ++b) {
        const float2 p = decode_pair_half((word >> (8u * b)) & 0xFFu);
        v[2u * b]      = p.x;
        v[2u * b + 1u] = p.y;
    }
}

// x[base..base+7] (base = 8*wi, 32B aligned when the call's x pointer is 16B aligned).
inline void load_x8(device const float* x, uint base, bool aligned, thread float* xv) {
    if (aligned) {
        device const float4* x4 = reinterpret_cast<device const float4*>(x + base);
        const float4 a = x4[0];
        const float4 b = x4[1];
        xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
        xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w;
    } else {
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) xv[i] = x[base + i];
    }
}

// sum_i wv[i] * xv[i], ascending i (wv is the e2m1 * 2^-14 decoded word), explicit fma.
inline float dot8(const thread float* wv, const thread float* xv) {
    float a = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) a = fma(wv[i], xv[i], a);
    return a;
}

// Add `dot` (scaled by 2^-14 from the half decode) times block scale s to acc.
// Fast path folds the 2^14 into the e8m0 exponent (2^(s-113), exact power-of-two shift for
// s in [0,240]; s == 0 gives 2^-113 == 2^-127 * 2^14 exactly). s >= 241 (where the shift
// would overflow; includes 0xFF NaN) recovers the unscaled product first, bitwise the old
// expression (asserted by tests/test_metal_equiv.cpp edge-scale case).
inline void add_scaled(thread float& acc, uchar s, float dot) {
    const uint sb = uint(s);
    if (sb < 241u) {
        acc = fma(as_type<float>((sb + 14u) << 23), dot, acc);
    } else {
        acc = fma(e8m0_to_float(s), dot * 16384.0f, acc);
    }
}

template <uint ROWS>
inline void batched_rows(device const uchar* W, device const float* X, device float* Y,
                         device const MatvecCall* calls, constant BatchedMatvecParams& p,
                         uint2 tgid, uint sgid, uint nsg, uint lane) {
    const uint r0 = (tgid.x * nsg + sgid) * ROWS;
    if (r0 >= p.N || tgid.y >= p.n_calls) return;  // uniform across the SIMD-group
    const MatvecCall c = calls[tgid.y];
    const uint words_per_row  = p.K / 8u;
    const uint blocks_per_row = p.K / 32u;
    const uint nr = min(ROWS, p.N - r0);
    device const float* x = X + c.x;
    const bool xal = ((ulong(x) & 15ul) == 0ul);
    device const uint*  wrow[ROWS];
    device const uchar* srow[ROWS];
    float acc[ROWS];
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) {
        wrow[r] = reinterpret_cast<device const uint*>(W + c.w) + ulong(r0 + r) * words_per_row;
        srow[r] = W + c.s + ulong(r0 + r) * blocks_per_row;
        acc[r] = 0.0f;
    }
    if (nr == ROWS && words_per_row == 96u) {
        // w1 shape (K=768): exactly 3 words per lane -> compile-time unroll 3
        #pragma unroll
        for (uint it = 0; it < 3u; ++it) {
            const uint wi = lane + 32u * it;
            float xv[8];
            load_x8(x, wi * 8u, xal, xv);
            #pragma unroll
            for (uint r = 0; r < ROWS; ++r) {
                float wv[8];
                decode_word8(wrow[r][wi], wv);
                add_scaled(acc[r], srow[r][wi >> 2], dot8(wv, xv));
            }
        }
    } else if (nr == ROWS) {
        #pragma unroll 4
        for (uint wi = lane; wi < words_per_row; wi += 32u) {
            float xv[8];
            load_x8(x, wi * 8u, xal, xv);
            #pragma unroll
            for (uint r = 0; r < ROWS; ++r) {
                float wv[8];
                decode_word8(wrow[r][wi], wv);
                add_scaled(acc[r], srow[r][wi >> 2], dot8(wv, xv));
            }
        }
    } else {
        for (uint wi = lane; wi < words_per_row; wi += 32u) {
            float xv[8];
            load_x8(x, wi * 8u, xal, xv);
            #pragma unroll
            for (uint r = 0; r < ROWS; ++r) {
                if (r < nr) {
                    const uint word = wrow[r][wi];
                    float wv[8];
                    decode_word8(word, wv);
                    add_scaled(acc[r], srow[r][wi >> 2], dot8(wv, xv));
                }
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) {
        if (r < nr) {
            const float v = simd_sum(acc[r]);
            if (lane == 0) Y[c.y + r0 + r] = v;
        }
    }
}

// Grouped form (prefill / verify expert-union batching). The calls of one expert share w/s;
// tiles of <= TILE calls are applied per row. The weight word + its block scale are loaded
// and decoded ONCE per (row, word) and reused for all nt calls of the tile (the old kernel
// re-decoded dot_word per call: up to 8x redundant decode at TILE=8); x loads are aligned
// float4 pairs; per-call accumulation order is unchanged -> bitwise the per-call kernel.

template <uint TILE>
inline void grouped_rows(device const uchar* W, device const float* X, device float* Y, device const GroupTile* tiles,
                         device const CallXY* xy, constant GroupedMatvecParams& p, uint2 tgid, uint sgid, uint nsg,
                         uint lane) {
    const uint row = tgid.x * nsg + sgid;
    if (row >= p.N || tgid.y >= p.n_tiles) return;  // uniform across the SIMD-group
    const GroupTile t = tiles[tgid.y];
    const uint nt = min(t.n, TILE);
    const uint words_per_row  = p.K / 8u;
    const uint blocks_per_row = p.K / 32u;
    device const uint*  wrow = reinterpret_cast<device const uint*>(W + t.w) + ulong(row) * words_per_row;
    device const uchar* srow = W + t.s + ulong(row) * blocks_per_row;
    device const float* x[TILE];
    bool xal[TILE];
    float acc[TILE];
    #pragma unroll
    for (uint j = 0; j < TILE; ++j) {
        x[j] = X + xy[t.c0 + min(j, nt - 1u)].x;
        xal[j] = ((ulong(x[j]) & 15ul) == 0ul);
        acc[j] = 0.0f;
    }
    if (nt == TILE) {
        for (uint wi = lane; wi < words_per_row; wi += 32u) {
            const uint sb = uint(srow[wi >> 2]);
            float wv[8];
            decode_word8(wrow[wi], wv);
            if (sb < 241u) {
                const float sf = as_type<float>((sb + 14u) << 23);
                #pragma unroll
                for (uint j = 0; j < TILE; ++j) {
                    float xv[8];
                    load_x8(x[j], wi * 8u, xal[j], xv);
                    acc[j] = fma(sf, dot8(wv, xv), acc[j]);
                }
            } else {
                const float sc = e8m0_to_float(uchar(sb));
                #pragma unroll
                for (uint j = 0; j < TILE; ++j) {
                    float xv[8];
                    load_x8(x[j], wi * 8u, xal[j], xv);
                    acc[j] = fma(sc, dot8(wv, xv) * 16384.0f, acc[j]);
                }
            }
        }
    } else {
        for (uint wi = lane; wi < words_per_row; wi += 32u) {
            const uchar s = srow[wi >> 2];
            const uint word = wrow[wi];
            float wv[8];
            decode_word8(word, wv);
            #pragma unroll
            for (uint j = 0; j < TILE; ++j) {
                if (j < nt) {
                    float xv[8];
                    load_x8(x[j], wi * 8u, xal[j], xv);
                    add_scaled(acc[j], s, dot8(wv, xv));
                }
            }
        }
    }
    #pragma unroll
    for (uint j = 0; j < TILE; ++j) {
        if (j < nt) {
            const float v = simd_sum(acc[j]);
            if (lane == 0) Y[xy[t.c0 + j].y + row] = v;
        }
    }
}

#endif

#if !MXFP4_SPLIT_HALF
#define BATCHED_KERNEL(NAME, ROWS)                                                                          \
    kernel void NAME(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],             \
                     device float* Y [[buffer(2)]], device const MatvecCall* calls [[buffer(3)]],          \
                     constant BatchedMatvecParams& p [[buffer(4)]],                                         \
                     uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
                     uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {    \
        batched_rows<ROWS>(W, X, Y, calls, p, tgid, sgid, nsg, lane);                                       \
    }
BATCHED_KERNEL(mxfp4_matvec_f32_batched, MXFP4_BATCH_ROWS)

#define GROUPED_KERNEL(NAME, TILE)                                                                          \
    kernel void NAME(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],              \
                     device float* Y [[buffer(2)]], device const GroupTile* tiles [[buffer(3)]],            \
                     device const CallXY* xy [[buffer(4)]], constant GroupedMatvecParams& p [[buffer(5)]],   \
                     uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
                     uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {     \
        grouped_rows<TILE>(W, X, Y, tiles, xy, p, tgid, sgid, nsg, lane);                                   \
    }
GROUPED_KERNEL(mxfp4_matvec_f32_grouped, MXFP4_GROUP_TILE)
GROUPED_KERNEL(mxfp4_matvec_f32_grouped_t2, 2)
GROUPED_KERNEL(mxfp4_matvec_f32_grouped_t4, 4)
#else
// split-half build: keep the original order (tests only exercise mxfp4_matvec_f32 here)
kernel void mxfp4_matvec_f32_batched(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],
                                     device float* Y [[buffer(2)]], device const MatvecCall* calls [[buffer(3)]],
                                     constant BatchedMatvecParams& p [[buffer(4)]],
                                     uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
                                     uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tgid.x * nsg + sgid;
    if (row >= p.N || tgid.y >= p.n_calls) return;
    const MatvecCall c = calls[tgid.y];
    const uint words_per_row  = p.K / 8u;
    const uint blocks_per_row = p.K / 32u;
    device const uint*  wrow = reinterpret_cast<device const uint*>(W + c.w) + row * words_per_row;
    device const uchar* srow = W + c.s + row * blocks_per_row;
    device const float* x = X + c.x;
    float acc = 0.0f;
    for (uint wi = lane; wi < words_per_row; wi += 32u) {
        const float scale = e8m0_to_float(srow[wi >> 2]);
        acc += scale * dot_word<float>(wrow[wi], wi, x);
    }
    acc = simd_sum(acc);
    if (lane == 0) Y[c.y + row] = acc;
}
template <uint TILE>
inline void grouped_rows_old(device const uchar* W, device const float* X, device float* Y, device const GroupTile* tiles,
                             device const CallXY* xy, constant GroupedMatvecParams& p, uint2 tgid, uint sgid, uint nsg,
                             uint lane) {
    const uint row = tgid.x * nsg + sgid;
    if (row >= p.N || tgid.y >= p.n_tiles) return;
    const GroupTile t = tiles[tgid.y];
    const uint nt = min(t.n, TILE);
    const uint words_per_row  = p.K / 8u;
    const uint blocks_per_row = p.K / 32u;
    device const uint*  wrow = reinterpret_cast<device const uint*>(W + t.w) + row * words_per_row;
    device const uchar* srow = W + t.s + row * blocks_per_row;
    device const float* x[TILE];
    float acc[TILE];
    for (uint j = 0; j < TILE; ++j) {
        x[j] = X + xy[t.c0 + min(j, nt - 1u)].x;
        acc[j] = 0.0f;
    }
    for (uint wi = lane; wi < words_per_row; wi += 32u) {
        const float scale = e8m0_to_float(srow[wi >> 2]);
        const uint word = wrow[wi];
        for (uint j = 0; j < TILE; ++j) if (j < nt) acc[j] += scale * dot_word<float>(word, wi, x[j]);
    }
    for (uint j = 0; j < TILE; ++j) {
        if (j < nt) { const float v = simd_sum(acc[j]); if (lane == 0) Y[xy[t.c0 + j].y + row] = v; }
    }
}
#define GROUPED_KERNEL(NAME, TILE)                                                                          \
    kernel void NAME(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],              \
                     device float* Y [[buffer(2)]], device const GroupTile* tiles [[buffer(3)]],            \
                     device const CallXY* xy [[buffer(4)]], constant GroupedMatvecParams& p [[buffer(5)]],   \
                     uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
                     uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {     \
        grouped_rows_old<TILE>(W, X, Y, tiles, xy, p, tgid, sgid, nsg, lane);                               \
    }
GROUPED_KERNEL(mxfp4_matvec_f32_grouped, MXFP4_GROUP_TILE)
GROUPED_KERNEL(mxfp4_matvec_f32_grouped_t2, 2)
GROUPED_KERNEL(mxfp4_matvec_f32_grouped_t4, 4)
#endif
