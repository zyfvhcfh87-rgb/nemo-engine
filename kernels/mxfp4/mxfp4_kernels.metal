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
    if (s == 0xFF) return NAN;
    if (s == 0)    return as_type<float>(0x00400000u);
    return as_type<float>(uint(s) << 23);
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
// offset x of X, writes y at element offset y of Y. Grid (ceil(N / nsg), n_calls). The
// per-row arithmetic is mxfp4_matvec<float>'s, line for line (same helpers, same
// lane-strided order, same simd_sum), so each call's y is bitwise the per-call kernel's.
struct BatchedMatvecParams { uint N; uint K; uint n_calls; };
struct MatvecCall { ulong w; ulong s; ulong x; ulong y; };

kernel void mxfp4_matvec_f32_batched(device const uchar*      W     [[buffer(0)]],
                                     device const float*      X     [[buffer(1)]],
                                     device float*            Y     [[buffer(2)]],
                                     device const MatvecCall* calls [[buffer(3)]],
                                     constant BatchedMatvecParams& p [[buffer(4)]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint sgid [[simdgroup_index_in_threadgroup]],
                                     uint nsg  [[simdgroups_per_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid.x * nsg + sgid;
    if (row >= p.N || tgid.y >= p.n_calls) return;  // uniform across the SIMD-group
    const MatvecCall c = calls[tgid.y];

    const uint words_per_row  = p.K / 8u;
    const uint blocks_per_row = p.K / 32u;
    device const uint*  wrow = reinterpret_cast<device const uint*>(W + c.w) + row * words_per_row;
    device const uchar* srow = W + c.s + row * blocks_per_row;
    device const float* x    = X + c.x;

    float acc = 0.0f;
    for (uint wi = lane; wi < words_per_row; wi += 32u) {
        const float scale = e8m0_to_float(srow[wi >> 2]);
        acc += scale * dot_word<float>(wrow[wi], wi, x);
    }

    acc = simd_sum(acc);
    if (lane == 0) Y[c.y + row] = acc;
}

// Grouped form (prefill expert-union batching): the calls of one expert (same w / s, the
// tokens that routed to it) are cut into tiles of <= MXFP4_GROUP_TILE calls; one
// threadgroup row of a tile loads each weight word + scale ONCE and applies it to every
// call of the tile, so an expert's bytes cross the memory system once per tile instead of
// once per (token, expert) pair. Each call keeps its own accumulator, updated with exactly
// mxfp4_matvec<float>'s expression in the same lane-strided order and reduced by the same
// simd_sum, so every y is bitwise the per-call / batched kernel's (asserted by
// tests/test_metal_equiv.cpp). Grid (ceil(N / nsg), n_tiles).
#ifndef MXFP4_GROUP_TILE
#define MXFP4_GROUP_TILE 8
#endif
struct GroupedMatvecParams { uint N; uint K; uint n_tiles; };
struct GroupTile { ulong w; ulong s; uint c0; uint n; };   // calls [c0, c0 + n) of the xy table
struct CallXY { ulong x; ulong y; };                         // element offsets into X / Y

// Small-tile instances (spec-decode round): a verify forward's union has mostly 1-call and a
// few 2-3-call experts; the 8-wide tile then spends its time on predicated dead accumulators
// (verify n = 3: experts 8.7 ms vs 2.6 ms at n = 1). TILE 2 / 4 run the identical per-call
// arithmetic with fewer accumulators -- bitwise the same y. The host picks the smallest
// tile >= the largest group.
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
        for (uint j = 0; j < TILE; ++j) {
            if (j < nt) acc[j] += scale * dot_word<float>(word, wi, x[j]);
        }
    }
    for (uint j = 0; j < TILE; ++j) {
        if (j < nt) {
            const float v = simd_sum(acc[j]);
            if (lane == 0) Y[xy[t.c0 + j].y + row] = v;
        }
    }
}

#define GROUPED_KERNEL(NAME, TILE)                                                                        \
    kernel void NAME(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],           \
                     device float* Y [[buffer(2)]], device const GroupTile* tiles [[buffer(3)]],         \
                     device const CallXY* xy [[buffer(4)]], constant GroupedMatvecParams& p [[buffer(5)]], \
                     uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
                     uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {  \
        grouped_rows<TILE>(W, X, Y, tiles, xy, p, tgid, sgid, nsg, lane);                                \
    }
GROUPED_KERNEL(mxfp4_matvec_f32_grouped, MXFP4_GROUP_TILE)
GROUPED_KERNEL(mxfp4_matvec_f32_grouped_t2, 2)
GROUPED_KERNEL(mxfp4_matvec_f32_grouped_t4, 4)
