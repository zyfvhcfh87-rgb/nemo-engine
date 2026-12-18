// Glue kernels for the batched Metal backend (batching round, REPORT-batching.md): the
// host-side work NemoModel used to do between backend ops, moved onto the GPU so one
// decode step needs no per-op readback. Each mirrors a src/core/cpu_ops.cpp reference:
//
//   wide_read_norm  out[t] = rmsnorm(bf16(sum_s coef[s] * streams[t, s]), w)   ref::wide_read_norm
//                   (coef[s] = sigmoid(read_logit[s]) is computed on the HOST with ref::sigmoid
//                   and passed in, so the mix weights are bit-identical to the CPU's)
//   wide_write      streams[t, s] = streams[t, s] * r[s] + u[t] * w[s]          ref::wide_write
//                   (w[s] = 2 sigmoid(write_logit), r[s] = 1 - max_forget sigmoid(-retention), host)
//   rmsnorm_rows    out[t] = x[t] * r * w,  r = 1 / sqrt(mean(x^2) + eps)       ref::rmsnorm
//   layer_norm_rows out[t] = (x - mu) / sqrt(var + eps) * w + b                  ref::layer_norm
//   vec_add         out = a + b
//   moe_combine     r[t, i] = 0 + sum_{c : tok[c] == t, ascending c} wt[c] * y[c, i]
//
// Exactness. `fp contract(off)` matches the CPU build's -ffp-contract=off, so the
// elementwise ops (wide_write, vec_add, moe_combine, the bf16 rounding and the final
// x * r * w products) round exactly like the reference: given identical inputs they are
// BITWISE equal to it. The reductions are f64 in the reference (sum x^2, mean, var) and
// Apple GPUs have no fp64. A plain fp32 reduction leaves r ~1 ulp off, which measurably
// moved the end-to-end logits (one extra bf16 flip on the conditioned test model: 1.4e-5
// -> 1.4e-2, REPORT-batching.md section 4). So the reductions run in DOUBLE-FLOAT (an
// unevaluated hi + lo fp32 pair: two_prod via fma, two_sum; ~2^-44 relative) and the
// normalizer is finished in double-float before the single rounding to fp32: r (and the
// layer_norm output) is the correctly rounded fp32 of the exact value -- what the
// reference's f64 computation rounds to, except within ~2^-44 of a rounding tie.
//
// Layout: one threadgroup per token row for the reductions (NT threads stride the row).

#include <metal_stdlib>
using namespace metal;

#pragma METAL fp contract(off)

constant uint MAXS = 16;   // wide-residual streams (the model has 2..4)

struct ReadNormParams { uint S; uint D; float eps; float coef[MAXS]; };
struct WriteParams { uint S; uint D; uint n; float w[MAXS]; float r[MAXS]; };
struct RowParams { uint D; float eps; uint has_w; };
struct AddParams { uint count; };
struct CombineParams { uint n; uint L; uint n_calls; };

// f32 -> bf16 -> f32, round to nearest even; NaN -> quiet NaN (== ref::bf16_round).
inline float bf16_round(float f) {
    uint u = as_type<uint>(f);
    if (isnan(f)) return as_type<float>(((u >> 16) | 0x40u) << 16);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return as_type<float>(u & 0xFFFF0000u);
}

// ---- double-float (hi + lo, |lo| <= ulp(hi)/2) ----------------------------------------
struct dd { float hi, lo; };
inline dd quick_two_sum(float a, float b) { const float s = a + b; return dd{s, b - (s - a)}; }
inline dd two_sum(float a, float b) {
    const float s = a + b, bb = s - a;
    return dd{s, (a - (s - bb)) + (b - bb)};
}
inline dd two_prod(float a, float b) { const float p = a * b; return dd{p, fma(a, b, -p)}; }
inline dd dd_add(dd a, dd b) {
    dd s = two_sum(a.hi, b.hi);
    const dd t = two_sum(a.lo, b.lo);
    s.lo = s.lo + t.hi;
    s = quick_two_sum(s.hi, s.lo);
    s.lo = s.lo + t.lo;
    return quick_two_sum(s.hi, s.lo);
}
inline dd dd_neg(dd a) { return dd{-a.hi, -a.lo}; }
inline dd dd_mul(dd a, dd b) {
    dd p = two_prod(a.hi, b.hi);
    p.lo = p.lo + (a.hi * b.lo + a.lo * b.hi);
    return quick_two_sum(p.hi, p.lo);
}
inline dd dd_div(dd a, dd b) {
    const float q1 = a.hi / b.hi;
    const dd r = dd_add(a, dd_neg(dd_mul(dd{q1, 0.0f}, b)));
    return quick_two_sum(q1, r.hi / b.hi);
}
// RN_fp32(1 / sqrt(v)), v > 0: fp32 estimate + one double-float Newton step.
inline float dd_rsqrt_round(dd v) {
    const float y = 1.0f / sqrt(v.hi);
    const dd vy2 = dd_mul(v, two_prod(y, y));
    const float e = (1.0f - vy2.hi) - vy2.lo;           // 1 - v y^2 (first subtraction exact)
    return y + y * e * 0.5f;
}
// sqrt(v) in double-float.
inline dd dd_sqrt(dd v) {
    const float s = sqrt(v.hi);
    const dd r = dd_add(v, dd_neg(two_prod(s, s)));
    return quick_two_sum(s, r.hi / (2.0f * s));
}

// Double-float sum over the threadgroup (NT threads, NT % 32 == 0); every thread gets it.
inline dd tg_sum(dd v, threadgroup float* sh, uint sg, uint lane, uint nsg) {
    for (ushort off = 16; off > 0; off >>= 1)
        v = dd_add(v, dd{simd_shuffle_down(v.hi, off), simd_shuffle_down(v.lo, off)});
    if (lane == 0) { sh[2 * sg] = v.hi; sh[2 * sg + 1] = v.lo; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        dd s = dd{sh[0], sh[1]};
        for (uint i = 1; i < nsg; ++i) s = dd_add(s, dd{sh[2 * i], sh[2 * i + 1]});
        sh[64] = s.hi;
        sh[65] = s.lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const dd s = dd{sh[64], sh[65]};
    threadgroup_barrier(mem_flags::mem_threadgroup);   // sh reusable by the caller
    return s;
}
// r = RN_fp32(1 / sqrt(ss / D + eps)), as ref::rmsnorm's float(1.0 / std::sqrt(ss / n + eps)).
inline float rms_factor(dd ss, uint D, float eps) {
    const dd mean = dd_div(ss, dd{float(D), 0.0f});
    return dd_rsqrt_round(dd_add(mean, dd{eps, 0.0f}));
}

#define ROW_ARGS                                                                                  \
    uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],            \
        uint nt [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],          \
        uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]

kernel void wide_read_norm(device const float* streams [[buffer(0)]], device const float* w [[buffer(1)]],
                           device float* out [[buffer(2)]], constant ReadNormParams& p [[buffer(3)]], ROW_ARGS) {
    threadgroup float sh[66];
    device const float* st = streams + ulong(t) * p.S * p.D;
    dd ss = dd{0.0f, 0.0f};
    for (uint d = tid; d < p.D; d += nt) {
        float m = 0.0f;
        for (uint s = 0; s < p.S; ++s) m = m + p.coef[s] * st[ulong(s) * p.D + d];
        m = bf16_round(m);
        ss = dd_add(ss, two_prod(m, m));
    }
    const float r = rms_factor(tg_sum(ss, sh, sg, lane, nsg), p.D, p.eps);
    for (uint d = tid; d < p.D; d += nt) {
        float m = 0.0f;
        for (uint s = 0; s < p.S; ++s) m = m + p.coef[s] * st[ulong(s) * p.D + d];
        m = bf16_round(m);
        out[ulong(t) * p.D + d] = m * r * w[d];
    }
}

// grid (ceil(D / 64), n) x 64 threads: one thread per (token, channel), all streams.
kernel void wide_write(device float* streams [[buffer(0)]], device const float* u [[buffer(1)]],
                       constant WriteParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, t = gid.y;
    if (d >= p.D || t >= p.n) return;
    const float ud = u[ulong(t) * p.D + d];
    device float* st = streams + ulong(t) * p.S * p.D;
    for (uint s = 0; s < p.S; ++s) {
        const ulong i = ulong(s) * p.D + d;
        st[i] = st[i] * p.r[s] + ud * p.w[s];
    }
}

kernel void rmsnorm_rows(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                         device float* out [[buffer(2)]], constant RowParams& p [[buffer(3)]], ROW_ARGS) {
    threadgroup float sh[66];
    device const float* xr = x + ulong(t) * p.D;
    dd ss = dd{0.0f, 0.0f};
    for (uint d = tid; d < p.D; d += nt) ss = dd_add(ss, two_prod(xr[d], xr[d]));
    const float r = rms_factor(tg_sum(ss, sh, sg, lane, nsg), p.D, p.eps);
    for (uint d = tid; d < p.D; d += nt) out[ulong(t) * p.D + d] = xr[d] * r * (p.has_w ? w[d] : 1.0f);
}

// == float((x - mu) / sqrt(var + eps) * w + b) with mu, var and the expression in f64.
kernel void layer_norm_rows(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                            device const float* b [[buffer(2)]], device float* out [[buffer(3)]],
                            constant RowParams& p [[buffer(4)]], ROW_ARGS) {
    threadgroup float sh[66];
    device const float* xr = x + ulong(t) * p.D;
    const dd Df = dd{float(p.D), 0.0f};
    dd s = dd{0.0f, 0.0f};
    for (uint d = tid; d < p.D; d += nt) s = dd_add(s, dd{xr[d], 0.0f});
    const dd mu = dd_div(tg_sum(s, sh, sg, lane, nsg), Df);
    dd v = dd{0.0f, 0.0f};
    for (uint d = tid; d < p.D; d += nt) {
        const dd c = dd_add(dd{xr[d], 0.0f}, dd_neg(mu));
        v = dd_add(v, dd_mul(c, c));
    }
    const dd sd = dd_sqrt(dd_add(dd_div(tg_sum(v, sh, sg, lane, nsg), Df), dd{p.eps, 0.0f}));
    for (uint d = tid; d < p.D; d += nt) {
        const dd c = dd_add(dd{xr[d], 0.0f}, dd_neg(mu));
        const dd y = dd_add(dd_mul(dd_div(c, sd), dd{w[d], 0.0f}), dd{b[d], 0.0f});
        out[ulong(t) * p.D + d] = y.hi + y.lo;
    }
}

struct CopyParams { uint count; };   // 16-byte units

kernel void vec_copy16(device const uint4* src [[buffer(0)]], device uint4* dst [[buffer(1)]],
                       constant CopyParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.count) dst[i] = src[i];
}

kernel void vec_add(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* out [[buffer(2)]],
                    constant AddParams& p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < p.count) out[i] = a[i] + b[i];
}

// grid (ceil(L / 64), n) x 64: thread (i, t) walks the calls in order (ascending expert,
// then token -- the order NemoModel issues them), exactly like the reference loop.
kernel void moe_combine(device const int* tok [[buffer(0)]], device const float* wt [[buffer(1)]],
                        device const float* ys [[buffer(2)]], device float* r [[buffer(3)]],
                        constant CombineParams& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, t = gid.y;
    if (i >= p.L || t >= p.n) return;
    float acc = 0.0f;
    for (uint c = 0; c < p.n_calls; ++c)
        if (uint(tok[c]) == t) acc = acc + wt[c] * ys[ulong(c) * p.L + i];
    r[ulong(t) * p.L + i] = acc;
}
