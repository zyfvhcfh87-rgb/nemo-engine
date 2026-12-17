"""GDP (Gated DeltaProduct) linear-attention layer: numpy reference.

SYNTHETIC DATA ONLY. Nothing in this file opens a checkpoint or weights file.

Reconstructed form (see REPORT-gdp.md for the derivation, citations and the list
of assumptions A1..A12). Per GDP layer, for one sequence, with x_t in R^3072:

  projections (engine matmuls, not part of the Metal kernels here)
    q_t = wq x_t            [3072]  = H x DK            (H=24, DK=128)
    k_t = wk x_t            [9216]  = H x NH x DK       (NH=num_householder=3)
    v_t = wv x_t            [4608]  = H x NH x DV       (DV=64)
    b_t = w_beta x_t        [72]    = H x NH
    (head-major channel order, settled against the reference: REPORT-crosscheck.md Q1)
    a_t = w_decay x_t       [24]    = H
    z_t = wo_gate x_t       [1536]  = H x DV

  short conv (A3): causal depthwise conv1d, kernel 4, then SiLU, separately on q,k,v
    y[t,c] = silu( sum_{i=0..3} w[c,i] * x[t-3+i, c] )   (x[<0] = conv state / 0)

  gates (A5, A6)
    beta_{t,j,h} = sigmoid(b_{t,j,h})               (x2 if allow_neg_eigval)
    g_{t,h}      = -exp(A_log_h) * softplus(a_{t,h} + dt_bias_h)   (log-decay <= 0)
    alpha_{t,h}  = exp(g_{t,h}) in (0, 1]

  normalisation (A7): q, k L2-normalised per head (eps 1e-6), q scaled by DK^-1/2

  recurrence (A1, A2, A4), state S_h in R^{DK x DV}, fp32:
    S <- alpha_t * S                                         (decay once per token)
    for j = 1..NH:                                           (NH Householder steps)
        S <- S + beta_{t,j} k_{t,j} (v_{t,j} - S^T k_{t,j})^T
           = (I - beta k k^T) S + beta k v^T
    o_t = S^T q_t                                            [DV] per head
  i.e. S_t = alpha_t * prod_j (I - beta_j k_j k_j^T) S_{t-1} + sum_j (...) beta_j k_j v_j^T

  output gate, "mamba2" (A8, A9): u = o * silu(z); y = RMSNorm_g(u) * o_norm.weight
    (RMS over groups of G channels; default G = DV = 64, i.e. per head)
  out = wo y                                                 [3072]
"""

from __future__ import annotations

import numpy as np

H = 24            # n_qk_heads == n_v_heads
DK = 128          # qk_head_dim
DV = 64           # v_head_dim
NH = 3            # num_householder
KCONV = 4         # conv_kernel_size
D_MODEL = 3072
L2_EPS = 1e-6
NORM_EPS = 1e-5

C_Q, C_K, C_V = H * DK, NH * H * DK, NH * H * DV        # 3072, 9216, 4608 conv channels


# ----------------------------------------------------------------------------- math
def sigmoid(x):
    x = np.asarray(x, np.float64)
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    x = np.asarray(x, np.float64)
    return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))


def l2norm(x, eps=L2_EPS):
    return x / np.sqrt((x * x).sum(-1, keepdims=True) + eps)


def bf16_round(x):
    """Round fp32 values to the nearest bf16 (RNE), returned as fp32."""
    b = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    b = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16
    return b.astype(np.uint32).view(np.float32)


def bf16_bits(x):
    return (bf16_round(x).view(np.uint32) >> 16).astype(np.uint16)


# ----------------------------------------------------------------------------- pieces
def causal_conv1d_silu(x, w, conv_state=None, activation=True):
    """Causal depthwise conv, kernel K, then SiLU.

    x [T, C]; w [C, K] (torch Conv1d weight [C, 1, K] squeezed; w[:, K-1] multiplies
    the current token); conv_state [K-1, C] = previous K-1 inputs, oldest first
    (zeros at sequence start). Returns (y [T, C], new_conv_state [K-1, C]).
    """
    x = np.asarray(x, np.float64)
    T, C = x.shape
    K = w.shape[1]
    if conv_state is None:
        conv_state = np.zeros((K - 1, C))
    xp = np.concatenate([np.asarray(conv_state, np.float64), x], 0)  # [T+K-1, C]
    y = np.zeros((T, C))
    for i in range(K):
        y += xp[i:i + T] * np.asarray(w, np.float64)[:, i]
    return (silu(y) if activation else y), xp[T:].copy()


def split_beta(b, h=H, layout="hnd"):
    """w_beta output rows [T, H*NH] -> [T, NH, H] (internal convention).
    Native checkpoint order is (h n), head-major (REPORT-crosscheck.md Q1);
    layout="nhd" is the superseded (n h) reading, kept only for negative controls."""
    T = b.shape[0]
    if layout == "hnd":
        return np.asarray(b).reshape(T, h, -1).transpose(0, 2, 1)
    return np.asarray(b).reshape(T, -1, h)


def gdp_gates(b_logits, a_logits, A_log, dt_bias, allow_neg_eigval=False, layout="hnd",
              lower_bound=None):
    """b_logits [T, H*NH] in native (h n) order, a_logits [T, H] -> beta [T,NH,H], g [T,H].
    lower_bound (gdp.decay.lower_bound; None = no clamp): g = max(g, lower_bound) on the log
    decay (fork gdp_log_decay.py:35)."""
    beta = split_beta(sigmoid(b_logits), a_logits.shape[1], layout)
    if allow_neg_eigval:
        beta = 2.0 * beta
    g = -np.exp(np.asarray(A_log, np.float64)) * softplus(np.asarray(a_logits, np.float64)
                                                          + np.asarray(dt_bias, np.float64))
    if lower_bound is not None:
        g = np.maximum(g, float(lower_bound))
    return beta, g


def gdp_recurrence(q, k, v, beta, g, state=None, scale=None, qk_l2norm=True,
                   decay_position="pre", dtype=np.float64):
    """Naive per-token Gated DeltaProduct recurrence.

    q [T,H,DK]; k [T,NH,H,DK]; v [T,NH,H,DV]; beta [T,NH,H]; g [T,H] (log-decay);
    state [H,DK,DV] or None (zeros). Returns (o [T,H,DV], S [H,DK,DV]).
    decay_position: "pre" (default, A4) multiplies S by alpha before the NH steps;
    "post" after them (used only as a negative control).
    """
    T, nh, h, dk = k.shape
    dv = v.shape[-1]
    if scale is None:
        scale = dk ** -0.5
    q = np.asarray(q, dtype)
    k = np.asarray(k, dtype)
    if qk_l2norm:
        q, k = l2norm(q), l2norm(k)
    q = q * scale
    v = np.asarray(v, dtype)
    beta = np.asarray(beta, dtype)
    alpha = np.exp(np.asarray(g, dtype))
    S = np.zeros((h, dk, dv), dtype) if state is None else np.array(state, dtype)
    o = np.zeros((T, h, dv), dtype)
    for t in range(T):
        if decay_position == "pre":
            S *= alpha[t][:, None, None]
        for j in range(nh):
            kk = k[t, j]                                       # [H, DK]
            u = np.einsum("hk,hkv->hv", kk, S)                 # S^T k
            S += beta[t, j][:, None, None] * kk[:, :, None] * (v[t, j] - u)[:, None, :]
        if decay_position == "post":
            S *= alpha[t][:, None, None]
        o[t] = np.einsum("hk,hkv->hv", q[t], S)
    return o, S


def delta_rule_matrix_form(q, k, v, beta, state=None):
    """Plain (ungated, single-step) delta rule, written independently in explicit
    Householder-matrix form: S_t = (I - b k k^T) S_{t-1} + b k v^T, o_t = S_t^T q_t.
    q, k already normalised/scaled by the caller. q [T,H,DK] k [T,H,DK] v [T,H,DV]."""
    T, h, dk = k.shape
    S = np.zeros((h, dk, v.shape[-1])) if state is None else np.array(state, np.float64)
    o = np.zeros((T, h, v.shape[-1]))
    I = np.eye(dk)
    for t in range(T):
        for hh in range(h):
            kk = k[t, hh][:, None]
            S[hh] = (I - beta[t, hh] * kk @ kk.T) @ S[hh] + beta[t, hh] * kk @ v[t, hh][None, :]
            o[t, hh] = S[hh].T @ q[t, hh]
    return o, S


def output_gate(o, z, w, group=DV, eps=NORM_EPS, norm_before_gate=False):
    """o, z [T, D] (D = H*DV); w [D]. mamba2 (norm_before_gate=False):
    y = RMSNorm_group(o * silu(z)) * w.  FLA/Qwen3-Next style (True):
    y = RMSNorm_group(o) * w * silu(z)."""
    o = np.asarray(o, np.float64)
    z = np.asarray(z, np.float64)
    T, D = o.shape
    x = o if norm_before_gate else o * silu(z)
    xg = x.reshape(T, D // group, group)
    y = (xg / np.sqrt((xg * xg).mean(-1, keepdims=True) + eps)).reshape(T, D) * w
    return y * silu(z) if norm_before_gate else y


# ----------------------------------------------------------------------------- layer
def split_qkv(qc, kc, vc, layout="hnd"):
    """Conv outputs -> head tensors q [T,H,DK], k [T,NH,H,DK], v [T,NH,H,DV].

    Native channel order of wk / wv (and of their convs) is (h n d), head-major:
    channel c of k is head c // (NH*DK), Householder step (c // DK) % NH. This is the
    reference vLLM ML5 mixer's `k.view(T, heads, num_householder, head_k_dim)`
    (REPORT-crosscheck.md Q1). The [T,NH,H,.] return shape is only this file's
    internal convention. layout="nhd" = superseded A2 reading (negative controls)."""
    T = qc.shape[0]
    q = qc.reshape(T, H, DK)
    if layout == "hnd":
        return (q, kc.reshape(T, H, NH, DK).transpose(0, 2, 1, 3),
                vc.reshape(T, H, NH, DV).transpose(0, 2, 1, 3))
    return q, kc.reshape(T, NH, H, DK), vc.reshape(T, NH, H, DV)


def to_native(x):
    """Internal [T, NH, H, ...] -> native head-major [T, H, NH, ...] (Metal layout)."""
    return np.ascontiguousarray(np.swapaxes(x, 1, 2))


def gdp_core(qp, kp, vp, bp, ap, zp, prm, cache=None, o_norm_group=DV,
             norm_before_gate=False, allow_neg_eigval=False, layout="hnd"):
    """Everything between the input projections and wo, from projected rows.
    qp [T,3072] kp [T,9216] vp [T,4608] bp [T,72] ap [T,24] zp [T,1536].
    prm: dict with q_conv, k_conv, v_conv ([C,4]), A_log, dt_bias ([24]), o_norm ([1536]).
    cache: dict(conv_q, conv_k, conv_v, S) or None. Returns (y [T,1536], new cache)."""
    cache = cache or {}
    qc, cq = causal_conv1d_silu(qp, prm["q_conv"], cache.get("conv_q"))
    kc, ck = causal_conv1d_silu(kp, prm["k_conv"], cache.get("conv_k"))
    vc, cv = causal_conv1d_silu(vp, prm["v_conv"], cache.get("conv_v"))
    q, k, v = split_qkv(qc, kc, vc, layout)
    beta, g = gdp_gates(bp, ap, prm["A_log"], prm["dt_bias"], allow_neg_eigval, layout)
    o, S = gdp_recurrence(q, k, v, beta, g, cache.get("S"))
    y = output_gate(o.reshape(o.shape[0], -1), zp, prm["o_norm"], o_norm_group,
                    norm_before_gate=norm_before_gate)
    return y, {"conv_q": cq, "conv_k": ck, "conv_v": cv, "S": S}


def gdp_layer(x, W, cache=None, **kw):
    """Full attention sub-layer x [T, D] -> [T, D_MODEL-like]. W holds wq wk wv w_beta
    w_decay wo_gate wo (rows x D) + the gdp_core params. D may be tiny for tests."""
    x = np.asarray(x, np.float64)
    W = {kk: np.asarray(vv, np.float64) for kk, vv in W.items()}
    y, cache = gdp_core(x @ W["wq"].T, x @ W["wk"].T, x @ W["wv"].T, x @ W["w_beta"].T,
                        x @ W["w_decay"].T, x @ W["wo_gate"].T, W, cache, **kw)
    return y @ W["wo"].T, cache


# ----------------------------------------------------------------------------- synthetic
def synth_params(rng, d_model=None):
    """Synthetic per-layer params at realistic magnitudes (A_log ~ log U(1,16),
    dt_bias = softplus^-1(dt), dt ~ logU(1e-3, 1e-1): Mamba-2 init)."""
    dt = np.exp(rng.uniform(np.log(1e-3), np.log(1e-1), H))
    p = {
        "q_conv": rng.standard_normal((C_Q, KCONV)) * 0.5,
        "k_conv": rng.standard_normal((C_K, KCONV)) * 0.5,
        "v_conv": rng.standard_normal((C_V, KCONV)) * 0.5,
        "A_log": np.log(rng.uniform(1, 16, H)),
        "dt_bias": dt + np.log(-np.expm1(-dt)),
        "o_norm": 1.0 + 0.1 * rng.standard_normal(H * DV),
    }
    if d_model:
        s = d_model ** -0.5
        for name, rows in (("wq", C_Q), ("wk", C_K), ("wv", C_V), ("w_beta", NH * H),
                           ("w_decay", H), ("wo_gate", H * DV)):
            p[name] = rng.standard_normal((rows, d_model)) * s
        p["wo"] = rng.standard_normal((d_model, H * DV)) * (H * DV) ** -0.5
    return {kk: vv.astype(np.float32) for kk, vv in p.items()}


def synth_projected(rng, T):
    """Synthetic projected rows (what wq/wk/... would produce), fp32."""
    f = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    return {"qp": f(T, C_Q), "kp": f(T, C_K), "vp": f(T, C_V), "bp": f(T, NH * H),
            "ap": f(T, H), "zp": f(T, H * DV)}


def synth_core_inputs(rng, T, nh=NH, decay=True):
    """Random post-conv/post-gate recurrence inputs (fp32)."""
    q = rng.standard_normal((T, H, DK)).astype(np.float32)
    k = rng.standard_normal((T, nh, H, DK)).astype(np.float32)
    v = rng.standard_normal((T, nh, H, DV)).astype(np.float32)
    beta = sigmoid(rng.standard_normal((T, nh, H))).astype(np.float32)
    if decay:
        g = (-np.exp(rng.uniform(0, np.log(16), H)) *
             softplus(rng.standard_normal((T, H)) - 4.0)).astype(np.float32)
    else:
        g = np.zeros((T, H), np.float32)
    return q, k, v, beta, g


# ----------------------------------------------------------------------------- properties
def column_norm_bound(k_normed_beta_v, g):
    """Rigorous per-(head, column) bound on ||S[:, :, c]||_2 after each token:
    B_t = alpha_t B_{t-1} + sum_j |beta_j| |v_{t,j,c}|  (valid for unit k, beta in [0,2],
    since ||I - beta k k^T||_2 <= 1). Input: (beta [T,NH,H], v [T,NH,H,DV])."""
    beta, v = k_normed_beta_v
    alpha = np.exp(np.asarray(g, np.float64))
    inc = (np.abs(beta)[..., None] * np.abs(v)).sum(1)    # [T,H,DV]
    B = np.zeros(inc.shape[1:])
    out = []
    for t in range(inc.shape[0]):
        B = alpha[t][:, None] * B + inc[t]
        out.append(B.copy())
    return np.stack(out)


def selftest(verbose=True):
    """Property tests on the reference alone. Returns list of (name, ok, detail)."""
    res = []
    rng = np.random.default_rng(0)

    def rep(name, ok, detail):
        res.append((name, bool(ok), detail))
        if verbose:
            print(f"[{'PASS' if ok else 'FAIL'}] ref: {name}: {detail}")

    # 1. zero decay, NH=1 -> plain delta rule (independent matrix-form implementation)
    T = 24
    q, k, v, beta, g = synth_core_inputs(rng, T, nh=1, decay=False)
    o, S = gdp_recurrence(q, k, v, beta, g)
    qn, kn = l2norm(q.astype(np.float64)) * DK ** -0.5, l2norm(k[:, 0].astype(np.float64))
    o2, S2 = delta_rule_matrix_form(qn, kn, v[:, 0], beta[:, 0])
    e = max(np.abs(o - o2).max() / np.abs(o2).max(), np.abs(S - S2).max() / np.abs(S2).max())
    rep("zero-decay NH=1 == plain delta rule", e < 1e-12, f"max rel diff {e:.2e}")

    # 2. zero decay, NH=3 -> plain delta rule over the 3T interleaved sub-token stream
    q, k, v, beta, g = synth_core_inputs(rng, T, nh=NH, decay=False)
    o, S = gdp_recurrence(q, k, v, beta, g)
    kn = l2norm(k.astype(np.float64)).reshape(T * NH, H, DK)
    qi = np.zeros((T * NH, H, DK))
    qi[NH - 1::NH] = l2norm(q.astype(np.float64)) * DK ** -0.5
    o2, S2 = delta_rule_matrix_form(qi, kn, v.reshape(T * NH, H, DV), beta.reshape(T * NH, H))
    o2 = o2[NH - 1::NH]
    e = max(np.abs(o - o2).max() / np.abs(o2).max(), np.abs(S - S2).max() / np.abs(S2).max())
    rep("zero-decay NH=3 == delta rule on interleaved 3T stream", e < 1e-12,
        f"max rel diff {e:.2e}")

    # 3. one token == closed DeltaProduct form: alpha*A S + B, A = prod of 3 Householders
    q, k, v, beta, g = synth_core_inputs(rng, 1)
    S0 = rng.standard_normal((H, DK, DV))
    _, S1 = gdp_recurrence(q, k, v, beta, g, state=S0)
    kn = l2norm(k[0].astype(np.float64))
    ok_err = 0.0
    I = np.eye(DK)
    for hh in range(H):
        A, B = I.copy(), np.zeros((DK, DV))
        for j in range(NH):
            Pj = I - beta[0, j, hh] * np.outer(kn[j, hh], kn[j, hh])
            A, B = Pj @ A, Pj @ B + beta[0, j, hh] * np.outer(kn[j, hh], v[0, j, hh])
        Sc = np.exp(np.float64(g[0, hh])) * A @ S0[hh] + B
        ok_err = max(ok_err, np.abs(S1[hh] - Sc).max() / np.abs(Sc).max())
        if hh == 0:
            ev = np.linalg.eigvals(A)
            sv = np.linalg.svd(A, compute_uv=False).max()
    rep("token update == alpha*prod_j(I-b_j k_j k_j^T) S + B (Householder product)",
        ok_err < 1e-12, f"max rel diff {ok_err:.2e}; head0 ||A||_2={sv:.6f}, "
        f"#eig!=1: {int((np.abs(ev - 1) > 1e-9).sum())} (<= NH={NH})")

    # 4. bounded state: rigorous per-column bound, decay and no decay, T=256
    for decay in (True, False):
        q, k, v, beta, g = synth_core_inputs(rng, 256, decay=decay)
        S = None
        worst, norms = 0.0, []
        B = column_norm_bound((beta, v), g)
        for t in range(256):
            _, S = gdp_recurrence(q[t:t + 1], k[t:t + 1], v[t:t + 1], beta[t:t + 1],
                                  g[t:t + 1], S)
            cn = np.sqrt((S * S).sum(1))                     # [H, DV]
            worst = max(worst, (cn / B[t]).max())
            norms.append(np.sqrt((S * S).sum()))
        late = max(norms[192:]) / max(norms[64:128]) if decay else float("nan")
        rep(f"bounded state ({'decay' if decay else 'no decay'}, T=256)",
            worst <= 1 + 1e-12 and np.isfinite(norms).all() and (not decay or late < 2.0),
            f"max ||S_col||/bound = {worst:.3f}, ||S||_F final {norms[-1]:.2f}"
            + (f", max late/early norm {late:.2f}" if decay else ""))

    # 5. conv causality + chunked conv == one-shot
    x = rng.standard_normal((40, 64))
    w = rng.standard_normal((64, KCONV))
    y, _ = causal_conv1d_silu(x, w)
    t0 = 17
    x2 = x.copy()
    x2[t0 + 1:] = rng.standard_normal(x2[t0 + 1:].shape) * 100
    y2, _ = causal_conv1d_silu(x2, w)
    dep = np.abs(y2[t0 + 1:] - y[t0 + 1:]).max()
    rep("conv causality (out[<=t0] independent of in[>t0])",
        np.array_equal(y[:t0 + 1], y2[:t0 + 1]) and dep > 0,
        f"identical up to t0={t0}; future still changes later outputs (max {dep:.1f})")
    ya, s = causal_conv1d_silu(x[:13], w)
    yb, _ = causal_conv1d_silu(x[13:], w, s)
    e = np.abs(np.concatenate([ya, yb]) - y).max()
    rep("conv chunked (13+27) with carried state == one-shot", e < 1e-13, f"max diff {e:.1e}")

    # 6. full layer (tiny d_model) causality + chunked == one-shot
    W = synth_params(rng, d_model=16)
    x = rng.standard_normal((32, 16)).astype(np.float32)
    y, _ = gdp_layer(x, W)
    x2 = x.copy()
    x2[t0 + 1:] += rng.standard_normal(x2[t0 + 1:].shape).astype(np.float32)
    y2, _ = gdp_layer(x2, W)
    rep("full-layer causality (d_model=16 synthetic)", np.array_equal(y[:t0 + 1], y2[:t0 + 1]),
        f"identical up to t0={t0}, diff after {np.abs(y2 - y)[t0 + 1:].max():.2e}")
    ya, c = gdp_layer(x[:5], W)
    yb, c = gdp_layer(x[5:6], W, c)
    yc, c = gdp_layer(x[6:], W, c)
    e = np.abs(np.concatenate([ya, yb, yc]) - y).max() / np.abs(y).max()
    rep("full-layer prefill(5)+decode(1)+prefill(26) == one-shot", e < 1e-12, f"rel {e:.1e}")

    # 7. channel order (REPORT-crosscheck.md Q1). Label every wk / wv / w_beta output
    # channel with the (head, step, dim) the reference assigns it - vLLM ML5
    # `k.view(T, heads, NH, DK)` on a contiguous row, i.e. c = (h*NH + j)*D + d,
    # written out as explicit loops (independent of split_qkv's reshape) - and check
    # split_qkv / split_beta put each label at [t, j, h, d].
    def labels(D):
        lab = np.zeros(H * NH * D)
        for hh in range(H):
            for j in range(NH):
                for d in range(D):
                    lab[(hh * NH + j) * D + d] = hh * 1e6 + j * 1e4 + d
        return np.tile(lab, (2, 1))
    _, kl, vl = split_qkv(np.zeros((2, C_Q)), labels(DK), labels(DV))
    bl = split_beta(labels(1), H)
    hh, jj = np.meshgrid(np.arange(H), np.arange(NH))            # [NH, H]
    ok = all(np.array_equal(x[1], hh[..., None] * 1e6 + jj[..., None] * 1e4 + np.arange(D))
             for x, D in ((kl, DK), (vl, DV)))
    ok &= np.array_equal(bl[1], hh * 1e6 + jj * 1e4)
    _, kold, _ = split_qkv(np.zeros((2, C_Q)), labels(DK), labels(DV), layout="nhd")
    rep("native channel order (h n d) for wk/wv, (h n) for w_beta [crosscheck Q1]",
        ok and not np.array_equal(kold, kl),
        "every channel lands at its reference (head, step, dim); old (n h d) reading differs")
    return res


if __name__ == "__main__":
    r = selftest()
    nf = sum(not ok for _, ok, _ in r)
    print(f"{len(r) - nf}/{len(r)} reference checks passed")
    raise SystemExit(1 if nf else 0)
