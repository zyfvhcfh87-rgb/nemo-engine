// GDP (Gated DeltaProduct) linear-attention kernels for nemo-engine.
//
// Implements, on already-projected rows, exactly the form documented in
// REPORT-gdp.md and kernels/gdp/gdp_ref.py:
//
//   gdp_conv_silu      causal depthwise conv (kernel 4) + SiLU, conv state carried
//   gdp_gates          beta = sigmoid(b) [x2 if neg-eigval], g = -exp(A_log)*softplus(a+dt_bias)
//                      [g = max(g, lower_bound) when gdp.decay.lower_bound is set]
//   gdp_prep           the three convs + gates in one dispatch (same per-thread code)
//   gdp_recurrence_*   per-token Gated DeltaProduct state update over a chunk
//                        S <- exp(g_t) S;  for j<NH: S <- S + b k (v - S^T k)^T;  o = S^T q
//   gdp_out_gate       mamba2 gated RMSNorm: RMSNorm_G(o*silu(z))*w  (or norm-before-gate)
//
// Layouts (row-major, fp32 unless noted):
//   q    [T, H, DK]          k    [T, H, NH, DK]      v [T, H, NH, DV]
//   beta [T, H, NH]          g    [T, H]  (log decay, <= 0)
//   k / v / beta are HEAD-MAJOR, i.e. exactly the channel order of the native
//   checkpoint's wk / wv / w_beta rows (and so of the conv / gates outputs, which
//   are consumed in place). Settled against the reference vLLM ML5 GDP mixer
//   (`k.view(T, heads, num_householder, head_k_dim)`); see REPORT-crosscheck.md Q1.
//   S    [H, DK, DV]  fp32 state, read at chunk start and written at chunk end
//   o    [T, H, DV]
//
// Recurrence mapping: the DV columns of S evolve independently given (k, v_c,
// beta, alpha), so one SIMD-group owns CPS columns of one head; each lane holds
// DK/32 = 4 rows x CPS columns of S in registers for the whole chunk. Every
// k^T S / q^T S dot product is a simd_sum - no threadgroup memory, no barriers.
// Grid: threadgroups (DV / (CPS * SG_PER_TG), H), 32 * SG_PER_TG threads each.

#include <metal_stdlib>
using namespace metal;

#define GDP_DK 128
#define GDP_ROWS (GDP_DK / 32)

struct RecParams {
    uint T;        // tokens in this chunk
    uint H;        // heads
    uint NH;       // householder steps per token
    uint DV;       // value head dim (columns of S)
    uint l2norm;   // 1: L2-normalise q and k per head inside the kernel
    float scale;   // q scale (DK^-1/2)
    float eps;     // L2-norm eps
};

template <typename Tin, int CPS>
static inline void gdp_recurrence_impl(device const Tin* q, device const Tin* k,
                                       device const Tin* v, device const float* beta,
                                       device const float* g, device float* S,
                                       device float* o, constant RecParams& p,
                                       uint h, uint col0, uint lane) {
    const uint DV = p.DV;
    device float* Sh = S + (ulong)h * GDP_DK * DV;
    float s[GDP_ROWS][CPS];
    for (int r = 0; r < GDP_ROWS; ++r)
        for (int c = 0; c < CPS; ++c)
            s[r][c] = Sh[(lane + 32 * r) * DV + col0 + c];

    for (uint t = 0; t < p.T; ++t) {
        const float alpha = exp(g[t * p.H + h]);
        for (int r = 0; r < GDP_ROWS; ++r)
            for (int c = 0; c < CPS; ++c) s[r][c] *= alpha;

        for (uint j = 0; j < p.NH; ++j) {
            // head-major (h n d): native checkpoint channel order, REPORT-crosscheck.md Q1
            const ulong kv = ((ulong)t * p.H + h) * p.NH + j;
            device const Tin* kp = k + kv * GDP_DK;
            float kr[GDP_ROWS];
            float ss = 0.0f;
            for (int r = 0; r < GDP_ROWS; ++r) {
                kr[r] = float(kp[lane + 32 * r]);
                ss = fma(kr[r], kr[r], ss);
            }
            if (p.l2norm) {
                const float inv = rsqrt(simd_sum(ss) + p.eps);
                for (int r = 0; r < GDP_ROWS; ++r) kr[r] *= inv;
            }
            const float b = beta[kv];
            device const Tin* vp = v + kv * DV + col0;
            for (int c = 0; c < CPS; ++c) {
                float part = 0.0f;
                for (int r = 0; r < GDP_ROWS; ++r) part = fma(s[r][c], kr[r], part);
                const float d = b * (float(vp[c]) - simd_sum(part));  // beta (v - S^T k)
                for (int r = 0; r < GDP_ROWS; ++r) s[r][c] = fma(kr[r], d, s[r][c]);
            }
        }

        device const Tin* qp = q + ((ulong)t * p.H + h) * GDP_DK;
        float qr[GDP_ROWS];
        float ss = 0.0f;
        for (int r = 0; r < GDP_ROWS; ++r) {
            qr[r] = float(qp[lane + 32 * r]);
            ss = fma(qr[r], qr[r], ss);
        }
        const float qs = p.l2norm ? p.scale * rsqrt(simd_sum(ss) + p.eps) : p.scale;
        for (int r = 0; r < GDP_ROWS; ++r) qr[r] *= qs;
        device float* op = o + ((ulong)t * p.H + h) * DV + col0;
        for (int c = 0; c < CPS; ++c) {
            float part = 0.0f;
            for (int r = 0; r < GDP_ROWS; ++r) part = fma(s[r][c], qr[r], part);
            const float oc = simd_sum(part);
            if (lane == 0) op[c] = oc;
        }
    }

    for (int r = 0; r < GDP_ROWS; ++r)
        for (int c = 0; c < CPS; ++c)
            Sh[(lane + 32 * r) * DV + col0 + c] = s[r][c];
}

#define GDP_REC_KERNEL(NAME, TIN, CPS)                                                   \
    kernel void NAME(device const TIN* q [[buffer(0)]], device const TIN* k [[buffer(1)]], \
                     device const TIN* v [[buffer(2)]],                                  \
                     device const float* beta [[buffer(3)]],                             \
                     device const float* g [[buffer(4)]], device float* S [[buffer(5)]], \
                     device float* o [[buffer(6)]], constant RecParams& p [[buffer(7)]], \
                     uint2 tgid [[threadgroup_position_in_grid]],                        \
                     uint sg [[simdgroup_index_in_threadgroup]],                         \
                     uint nsg [[simdgroups_per_threadgroup]],                            \
                     uint lane [[thread_index_in_simdgroup]]) {                          \
        const uint col0 = (tgid.x * nsg + sg) * CPS;                                     \
        if (col0 + CPS > p.DV || tgid.y >= p.H) return;                                  \
        gdp_recurrence_impl<TIN, CPS>(q, k, v, beta, g, S, o, p, tgid.y, col0, lane);    \
    }

GDP_REC_KERNEL(gdp_recurrence_f32_c1, float, 1)
GDP_REC_KERNEL(gdp_recurrence_f32_c2, float, 2)
GDP_REC_KERNEL(gdp_recurrence_f32_c4, float, 4)
GDP_REC_KERNEL(gdp_recurrence_bf16_c2, bfloat, 2)

// ------------------------------------------------------------------ conv + SiLU
struct ConvParams { uint T; uint C; };

// One thread per channel walks the chunk with a 3-tap register window.
// x [T, C]; w [C, 4] (w[c,3] multiplies the current token); cs [3, C] in/out =
// previous 3 inputs, oldest first; y [T, C] = silu(conv).
inline void conv_silu_ch(device const float* x, device const float* w, device float* cs, device float* y,
                         uint T, uint C, uint c) {
    const float4 wc = ((device const float4*)w)[c];
    float x0 = cs[c], x1 = cs[C + c], x2 = cs[2 * C + c];
    for (uint t = 0; t < T; ++t) {
        const float xt = x[(ulong)t * C + c];
        float acc = x0 * wc.x;
        acc = fma(x1, wc.y, acc);
        acc = fma(x2, wc.z, acc);
        acc = fma(xt, wc.w, acc);
        y[(ulong)t * C + c] = acc / (1.0f + exp(-acc));
        x0 = x1; x1 = x2; x2 = xt;
    }
    cs[c] = x0; cs[C + c] = x1; cs[2 * C + c] = x2;
}

kernel void gdp_conv_silu(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                          device float* cs [[buffer(2)]], device float* y [[buffer(3)]],
                          constant ConvParams& p [[buffer(4)]],
                          uint c [[thread_position_in_grid]]) {
    if (c >= p.C) return;
    conv_silu_ch(x, w, cs, y, p.T, p.C, c);
}

// ------------------------------------------------------------------ gates
// has_lb / lb: gdp.decay.lower_bound (params.json; null in released configs). When set,
// g = max(g, lb) on the LOG decay (fork gdp_log_decay.py:35). metal-wiring round.
struct GateParams { uint T; uint H; uint NH; uint neg_eig; uint has_lb; float lb; };

// grid (NH*H + H, T): columns [0, NH*H) -> beta, [NH*H, NH*H+H) -> g.
// Elementwise, so beta keeps w_beta's native (h n) order = the recurrence's [T, H, NH].
inline void gates_el(device const float* b_logit, device const float* a_logit, device const float* A_log,
                     device const float* dt_bias, device float* beta, device float* g, constant GateParams& p,
                     uint i, uint t) {
    const uint nb = p.NH * p.H;
    if (i < nb) {
        const float x = b_logit[t * nb + i];
        const float e = exp(-fabs(x));
        const float sg = x >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
        beta[t * nb + i] = p.neg_eig ? 2.0f * sg : sg;
    } else {
        const uint h = i - nb;
        const float x = a_logit[t * p.H + h] + dt_bias[h];
        const float sp = max(x, 0.0f) + log(1.0f + exp(-fabs(x)));  // stable softplus
        const float gv = -exp(A_log[h]) * sp;
        g[t * p.H + h] = p.has_lb ? max(gv, p.lb) : gv;
    }
}

kernel void gdp_gates(device const float* b_logit [[buffer(0)]],  // [T, H*NH] (h n)
                      device const float* a_logit [[buffer(1)]],  // [T, H]
                      device const float* A_log [[buffer(2)]],    // [H]
                      device const float* dt_bias [[buffer(3)]],  // [H]
                      device float* beta [[buffer(4)]],           // [T, H*NH] (h n)
                      device float* g [[buffer(5)]],              // [T, H]
                      constant GateParams& p [[buffer(6)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const uint nb = p.NH * p.H, t = gid.y, i = gid.x;
    if (t >= p.T || i >= nb + p.H) return;
    gates_el(b_logit, a_logit, A_log, dt_bias, beta, g, p, i, t);
}

// ------------------------------------------------------------------ conv q/k/v + gates, one dispatch
// Dense-wide round: decode pays a fixed cost per serial dispatch, and these four are tiny.
// 1-D grid: threads [0, cq) q conv, [cq, cq+ck) k, [cq+ck, cq+ck+cv) v (one channel each, as
// gdp_conv_silu), then T * (NH*H + H) gate elements (i, t) as gdp_gates. Same per-thread code
// (conv_silu_ch / gates_el), so bitwise the four dispatches.
struct PrepParams { uint cq; uint ck; uint cv; uint pad; GateParams g; };

kernel void gdp_prep(device const float* xq [[buffer(0)]], device const float* wq [[buffer(1)]],
                     device float* csq [[buffer(2)]], device float* yq [[buffer(3)]],
                     device const float* xk [[buffer(4)]], device const float* wk [[buffer(5)]],
                     device float* csk [[buffer(6)]], device float* yk [[buffer(7)]],
                     device const float* xv [[buffer(8)]], device const float* wv [[buffer(9)]],
                     device float* csv [[buffer(10)]], device float* yv [[buffer(11)]],
                     device const float* b_logit [[buffer(12)]], device const float* a_logit [[buffer(13)]],
                     device const float* A_log [[buffer(14)]], device const float* dt_bias [[buffer(15)]],
                     device float* beta [[buffer(16)]], device float* g [[buffer(17)]],
                     constant PrepParams& p [[buffer(18)]],
                     uint c [[thread_position_in_grid]]) {
    const uint T = p.g.T;
    if (c < p.cq) { conv_silu_ch(xq, wq, csq, yq, T, p.cq, c); return; }
    c -= p.cq;
    if (c < p.ck) { conv_silu_ch(xk, wk, csk, yk, T, p.ck, c); return; }
    c -= p.ck;
    if (c < p.cv) { conv_silu_ch(xv, wv, csv, yv, T, p.cv, c); return; }
    c -= p.cv;
    const uint ng = p.g.NH * p.g.H + p.g.H;
    if (c >= T * ng) return;
    gates_el(b_logit, a_logit, A_log, dt_bias, beta, g, p.g, c % ng, c / ng);
}

// ------------------------------------------------------------------ output gate
struct OutParams { uint T; uint D; uint G; uint norm_before_gate; float eps; };

// grid (D/G, T) threadgroups; each threadgroup normalises one group of G channels.
kernel void gdp_out_gate(device const float* o [[buffer(0)]],  // [T, D]
                         device const float* z [[buffer(1)]],  // [T, D]
                         device const float* w [[buffer(2)]],  // [D]
                         device float* y [[buffer(3)]],        // [T, D]
                         constant OutParams& p [[buffer(4)]],
                         uint2 tgid [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint2 ntg2 [[threads_per_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint nsg [[simdgroups_per_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[32];
    const uint ntg = ntg2.x;  // 1-D threadgroups
    const ulong base = (ulong)tgid.y * p.D + (ulong)tgid.x * p.G;
    float ss = 0.0f;
    for (uint e = tid; e < p.G; e += ntg) {
        const float zz = z[base + e];
        const float x = p.norm_before_gate ? o[base + e] : o[base + e] * (zz / (1.0f + exp(-zz)));
        ss = fma(x, x, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < nsg; ++i) tot += partial[i];
    const float inv = rsqrt(tot / float(p.G) + p.eps);
    for (uint e = tid; e < p.G; e += ntg) {
        const float zz = z[base + e];
        const float sz = zz / (1.0f + exp(-zz));
        const ulong ch = (ulong)tgid.x * p.G + e;
        y[base + e] = p.norm_before_gate ? o[base + e] * inv * w[ch] * sz
                                         : o[base + e] * sz * inv * w[ch];
    }
}
