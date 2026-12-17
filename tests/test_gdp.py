"""GDP linear attention: Metal kernels vs numpy reference + property checks + timing.

SYNTHETIC DATA ONLY: every tensor is generated with numpy. No checkpoint, weights or
manifest file is opened. Largest single buffer: k at T=256 (256*9216*4 B = 9.4 MB).

Run:  make -C kernels/gdp test     (or: .venv/bin/python tests/test_gdp.py)
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GDP = os.path.join(ROOT, "kernels", "gdp")
sys.path.insert(0, GDP)
import gdp_ref as ref  # noqa: E402

BUILD = os.path.join(GDP, "build")
IO = os.path.join(BUILD, "io")
HARNESS = os.path.join(BUILD, "gdp_harness")
SRC = os.path.join(GDP, "gdp_kernels.metal")
METALLIB = os.path.join(BUILD, "gdp_kernels.metallib")
REL_TOL = 1e-4
H, DK, DV, NH = ref.H, ref.DK, ref.DV, ref.NH

results = []   # (name, ok, detail)
timings = []   # (label, T, info)
LIB = SRC


def check(name, ok, detail):
    results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def build():
    subprocess.run(["make", "-C", GDP, "all"], check=True, capture_output=True, text=True)
    r = subprocess.run(["make", "-C", GDP, "metallib"], capture_output=True, text=True)
    if r.returncode == 0 and os.path.exists(METALLIB):
        print("offline compile (xcrun -sdk macosx metal): OK")
        return METALLIB
    errs = [l for l in r.stderr.splitlines() if "error:" in l and "make:" not in l]
    print("offline compile (xcrun -sdk macosx metal): UNAVAILABLE ->",
          (errs or ["?"])[0].strip())
    print("  using runtime compile of gdp_kernels.metal (newLibraryWithSource, MathModeSafe)")
    return SRC


_ctr = [0]


def run(kernel, grid, tg, bufs, params, iters=0, label=None, T=None):
    """bufs: list of ('in', arr) | ('out', nbytes) | ('io', arr). Returns list of output
    byte-arrays (np.uint8) for out/io buffers, in order."""
    os.makedirs(IO, exist_ok=True)
    _ctr[0] += 1
    tag = f"{kernel}.{_ctr[0]}"
    cmd = [HARNESS, LIB, kernel, "--grid", *map(str, grid), "--tg", *map(str, tg)]
    outs = []
    for i, (kind, x) in enumerate(bufs):
        pin, pout = os.path.join(IO, f"{tag}.{i}.in"), os.path.join(IO, f"{tag}.{i}.out")
        if kind in ("in", "io"):
            np.ascontiguousarray(x).tofile(pin)
        if kind == "in":
            cmd += ["--in", pin]
        elif kind == "out":
            cmd += ["--out", pout, str(int(x))]
            outs.append(pout)
        else:
            cmd += ["--io", pin, pout]
            outs.append(pout)
    pp = os.path.join(IO, f"{tag}.params")
    with open(pp, "wb") as f:
        f.write(params)
    cmd += ["--params", pp, "--iters", str(iters)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"harness failed ({kernel}): {r.stderr.strip()}")
    if iters:
        timings.append((label or kernel, T, json.loads(r.stdout.strip().splitlines()[-1])))
    data = [np.fromfile(p, np.uint8) for p in outs]
    for fn in os.listdir(IO):
        if fn.startswith(tag + "."):
            os.remove(os.path.join(IO, fn))
    return data


f32 = lambda b: b.view(np.float32)  # noqa: E731


# --------------------------------------------------------------------------- wrappers
def m_conv(x, w, cs=None, iters=0, label=None):
    T, C = x.shape
    cs = np.zeros((3, C), np.float32) if cs is None else cs
    csn, y = run("gdp_conv_silu", ((C + 255) // 256, 1, 1), (256, 1, 1),
                 [("in", x.astype(np.float32)), ("in", w.astype(np.float32)),
                  ("io", cs.astype(np.float32)), ("out", T * C * 4)],
                 struct.pack("<2I", T, C), iters, label, T)
    return f32(y).reshape(T, C), f32(csn).reshape(3, C)


def m_gates(b, a, A_log, dt_bias, neg=False, iters=0, native=False, lower_bound=None):
    """b in native w_beta (h n) order. Returns beta as [T,NH,H] (ref convention), or
    with native=True as the kernel wrote it, [T,H,NH] (what the recurrence reads)."""
    T = b.shape[0]
    nb = b.shape[1]
    beta, g = run("gdp_gates", ((nb + H + 31) // 32, T, 1), (32, 1, 1),
                  [("in", b.astype(np.float32)), ("in", a.astype(np.float32)),
                   ("in", A_log.astype(np.float32)), ("in", dt_bias.astype(np.float32)),
                   ("out", T * nb * 4), ("out", T * H * 4)],
                  struct.pack("<5If", T, H, nb // H, int(neg), int(lower_bound is not None),
                              0.0 if lower_bound is None else lower_bound), iters, "gdp_gates", T)
    beta = f32(beta).reshape(T, H, nb // H)
    return (beta if native else ref.split_beta(beta.reshape(T, nb), H)), f32(g).reshape(T, H)


def m_rec(q, k, v, beta, g, S=None, cps=2, sg=4, kind="f32", l2norm=True, iters=0,
          native=False):
    """k [T,NH,H,DK], v [T,NH,H,DV], beta [T,NH,H] in the ref convention, converted to
    the kernel's native head-major layout here; native=True: already [T,H,NH,.]."""
    if not native:
        k, v, beta = ref.to_native(k), ref.to_native(v), ref.to_native(beta)
    T, nh = k.shape[0], k.shape[2]
    S = np.zeros((H, DK, DV), np.float32) if S is None else S
    if kind == "bf16":
        q, k, v = ref.bf16_bits(q), ref.bf16_bits(k), ref.bf16_bits(v)
    else:
        q, k, v = (np.asarray(a, np.float32) for a in (q, k, v))
    name = f"gdp_recurrence_{kind}_c{cps}"
    Sn, o = run(name, (DV // (cps * sg), H, 1), (32 * sg, 1, 1),
                [("in", q), ("in", k), ("in", v), ("in", beta.astype(np.float32)),
                 ("in", g.astype(np.float32)), ("io", S.astype(np.float32)),
                 ("out", T * H * DV * 4)],
                struct.pack("<5I2f", T, H, nh, DV, int(l2norm), DK ** -0.5, ref.L2_EPS),
                iters, f"{name} sg={sg}", T)
    return f32(o).reshape(T, H, DV), f32(Sn).reshape(H, DK, DV)


def m_out(o, z, w, G=DV, nbg=False, iters=0):
    T, D = o.shape
    ntg = min(256, G)
    (y,) = run("gdp_out_gate", (D // G, T, 1), (ntg, 1, 1),
               [("in", o.astype(np.float32)), ("in", z.astype(np.float32)),
                ("in", w.astype(np.float32)), ("out", T * D * 4)],
               struct.pack("<4If", T, D, G, int(nbg), ref.NORM_EPS), iters,
               f"gdp_out_gate G={G}", T)
    return f32(y).reshape(T, D)


def rel(a, b):
    """(max|a-b| / max|b|, elementwise |a-b|/max(|b|, 1e-2*max|b|))."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    err = np.abs(a - b)
    sc = np.abs(b).max()
    return err.max() / sc, (err / np.maximum(np.abs(b), 1e-2 * sc)).max()


def cmp(name, pairs, tol=REL_TOL):
    parts, ok = [], True
    for lab, a, b in pairs:
        n, e = rel(a, b)
        ok &= bool(np.isfinite(a).all() and n < tol)
        parts.append(f"{lab} max|d|/max|ref|={n:.2e} (elem {e:.1e})")
    check(name, ok, "; ".join(parts))


# --------------------------------------------------------------------------- tests
def test_conv(rng):
    C = ref.C_Q + ref.C_K + ref.C_V
    w = rng.standard_normal((C, 4)).astype(np.float32) * 0.5
    cs0 = rng.standard_normal((3, C)).astype(np.float32)
    x = rng.standard_normal((64, C)).astype(np.float32)
    y, cs = m_conv(x, w, cs0)
    yr, csr = ref.causal_conv1d_silu(x, w, cs0)
    cmp("conv k4+SiLU T=64 C=16896 (q|k|v), carried-in state", [("y", y, yr), ("state", cs, csr)])

    wq, xq = w[:ref.C_Q], rng.standard_normal((256, ref.C_Q)).astype(np.float32)
    y, _ = m_conv(xq, wq)
    yr, _ = ref.causal_conv1d_silu(xq, wq)
    cmp("conv k4+SiLU T=256 C=3072", [("y", y, yr)])

    ys, cs = [], None
    for c in range(4):
        yc, cs = m_conv(xq[64 * c:64 * (c + 1)], wq, cs)
        ys.append(yc)
    check("Metal conv 4x64 chunks with carried state == one-shot T=256 (bitwise)",
          np.array_equal(np.concatenate(ys), y), "exact")

    t0 = 100
    x2 = xq.copy()
    x2[t0 + 1:] = rng.standard_normal(x2[t0 + 1:].shape).astype(np.float32) * 50
    y2, _ = m_conv(x2, wq)
    check("Metal conv causality: out[<=t0] bitwise unchanged when in[>t0] changes",
          np.array_equal(y[:t0 + 1], y2[:t0 + 1]) and not np.array_equal(y[t0 + 1:], y2[t0 + 1:]),
          f"t0={t0}, T=256, later outputs moved by up to {np.abs(y2 - y)[t0 + 1:].max():.1f}")


def test_gates(rng):
    T = 256
    b = (rng.standard_normal((T, NH * H)) * 6).astype(np.float32)
    a = (rng.standard_normal((T, H)) * 6).astype(np.float32)
    b[0, :4] = [40, -40, 88, -88]
    a[0, :4] = [40, -40, 88, -88]
    p = ref.synth_params(rng)
    for neg in (False, True):
        beta, g = m_gates(b, a, p["A_log"], p["dt_bias"], neg)
        br, gr = ref.gdp_gates(b, a, p["A_log"], p["dt_bias"], neg)
        cmp(f"gates T=256 (beta=sigmoid{' x2' if neg else ''}, g=-exp(A_log)softplus(a+dt_bias))"
            " incl. |logit| up to 88", [("beta", beta, br), ("g", g, gr)])
    # gdp.decay.lower_bound (metal-wiring): g = max(g, lb); pick lb at the median of g so
    # about half the entries clamp, and check the clamp is exact (the bound is an f32).
    _, g0 = ref.gdp_gates(b, a, p["A_log"], p["dt_bias"])
    lb = float(np.float32(np.median(g0)))
    beta, g = m_gates(b, a, p["A_log"], p["dt_bias"], lower_bound=lb)
    br, gr = ref.gdp_gates(b, a, p["A_log"], p["dt_bias"], lower_bound=lb)
    clamped = g0 < lb
    check(f"gates lower_bound={lb:.4f}: clamped entries == lb exactly, others unchanged",
          np.all(g[clamped] == np.float32(lb)) and clamped.sum() > 0 and np.all(g[~clamped] > np.float32(lb) - 1e-6),
          f"{int(clamped.sum())}/{clamped.size} clamped")
    cmp("gates with lower_bound vs reference", [("beta", beta, br), ("g", g, gr)])


def test_recurrence(rng):
    # 1. Metal vs reference, all 24 heads, NH=3, with decay and nonzero start state
    for T, cpss in ((64, (1, 2, 4)), (256, (2,))):
        q, k, v, beta, g = ref.synth_core_inputs(rng, T)
        S0 = (rng.standard_normal((H, DK, DV)) * 0.5).astype(np.float32)
        orf, Srf = ref.gdp_recurrence(q, k, v, beta, g, S0)
        for cps in cpss:
            o, S = m_rec(q, k, v, beta, g, S0, cps=cps)
            cmp(f"recurrence T={T} H=24 NH=3 fp32, CPS={cps}", [("o", o, orf), ("S_T", S, Srf)])
        if T == 256:
            q256 = (q, k, v, beta, g, S0, o, S)

    # 2. chunked (4x64, state carried through device memory) == one-shot, bitwise
    q, k, v, beta, g, S0, o_full, S_full = q256
    Sc, os_ = S0, []
    for c in range(4):
        sl = slice(64 * c, 64 * (c + 1))
        oc, Sc = m_rec(q[sl], k[sl], v[sl], beta[sl], g[sl], Sc)
        os_.append(oc)
    check("Metal recurrence 4x64 chunks == one-shot T=256 (bitwise)",
          np.array_equal(np.concatenate(os_), o_full) and np.array_equal(Sc, S_full), "exact")

    # 3. zero-decay limit == plain delta rule (independent matrix-form reference)
    T = 64
    q, k, v, beta, g = ref.synth_core_inputs(rng, T, nh=1, decay=False)
    o, S = m_rec(q, k, v, beta, g)
    qn = ref.l2norm(q.astype(np.float64)) * DK ** -0.5
    o2, S2 = ref.delta_rule_matrix_form(qn, ref.l2norm(k[:, 0].astype(np.float64)), v[:, 0],
                                        beta[:, 0])
    cmp("zero-decay (g=0) NH=1 Metal == plain delta rule (matrix form)", [("o", o, o2), ("S", S, S2)])
    q, k, v, beta, g = ref.synth_core_inputs(rng, T, nh=NH, decay=False)
    o, S = m_rec(q, k, v, beta, g)
    qi = np.zeros((T * NH, H, DK))
    qi[NH - 1::NH] = ref.l2norm(q.astype(np.float64)) * DK ** -0.5
    o2, S2 = ref.delta_rule_matrix_form(qi, ref.l2norm(k.astype(np.float64)).reshape(T * NH, H, DK),
                                        v.reshape(T * NH, H, DV), beta.reshape(T * NH, H))
    cmp("zero-decay (g=0) NH=3 Metal == delta rule over interleaved 3T stream",
        [("o", o, o2[NH - 1::NH]), ("S", S, S2)])

    # 4. causality on Metal: all inputs at t > t0 perturbed
    q, k, v, beta, g = ref.synth_core_inputs(rng, T)
    o, _ = m_rec(q, k, v, beta, g)
    t0 = 31
    q2, k2, v2, b2, g2 = ref.synth_core_inputs(rng, T)
    pert = [np.concatenate([a[:t0 + 1], b_[t0 + 1:]]) for a, b_ in
            ((q, q2), (k, k2), (v, v2), (beta, b2), (g, g2))]
    o2, _ = m_rec(*pert)
    check("Metal recurrence causality: o[<=t0] bitwise unchanged when q/k/v/beta/g[>t0] change",
          np.array_equal(o[:t0 + 1], o2[:t0 + 1]) and not np.array_equal(o[t0 + 1:], o2[t0 + 1:]),
          f"t0={t0}, T={T}")

    # 5. bounded state on Metal (rigorous per-column bound), decay and no decay, T=256
    for decay in (True, False):
        q, k, v, beta, g = ref.synth_core_inputs(rng, 256, decay=decay)
        _, S = m_rec(q, k, v, beta, g)
        B = ref.column_norm_bound((beta, v), g)[-1]
        ratio = (np.sqrt((S.astype(np.float64) ** 2).sum(1)) / B).max()
        check(f"Metal state bounded ({'decay' if decay else 'no decay'}, T=256): "
              "||S[:,:,c]|| <= B_T", np.isfinite(S).all() and ratio <= 1 + 1e-5,
              f"max ||S_col||/B_T = {ratio:.3f}, ||S||_F = {np.sqrt((S ** 2).sum()):.1f}")

    # 6. bf16 q/k/v inputs (state fp32), compared to reference on the rounded inputs
    q, k, v, beta, g = ref.synth_core_inputs(rng, 64)
    o, S = m_rec(q, k, v, beta, g, kind="bf16")
    orf, Srf = ref.gdp_recurrence(ref.bf16_round(q), ref.bf16_round(k), ref.bf16_round(v), beta, g)
    cmp("recurrence T=64 bf16 q/k/v, fp32 state", [("o", o, orf), ("S_T", S, Srf)])

    # 7. negative controls: the comparison must detect a different recurrence/layout.
    # The superseded reading (pre-crosscheck A2) took the same flat channels as (n h d).
    q, k, v, beta, g = ref.synth_core_inputs(rng, 64)
    o, _ = m_rec(q, k, v, beta, g)
    o_post, _ = ref.gdp_recurrence(q, k, v, beta, g, decay_position="post")
    n1, _ = rel(o, o_post)
    k_nhd = ref.to_native(k).reshape(64, NH, H, DK)
    v_nhd = ref.to_native(v).reshape(64, NH, H, DV)
    b_nh = ref.to_native(beta).reshape(64, NH, H)
    o_nhd, _ = ref.gdp_recurrence(q, k_nhd, v_nhd, b_nh, g)
    n2, _ = rel(o, o_nhd)
    check("negative controls: decay-after-steps and old (n h d) channel reading are detected",
          n1 > 100 * REL_TOL and n2 > 100 * REL_TOL,
          f"vs decay-post {n1:.2e}, vs (n h d) reading {n2:.2e} (must exceed {100 * REL_TOL:.0e})")


def test_out_gate(rng):
    T = 256
    o = rng.standard_normal((T, H * DV)).astype(np.float32)
    z = (rng.standard_normal((T, H * DV)) * 2).astype(np.float32)
    w = (1 + 0.1 * rng.standard_normal(H * DV)).astype(np.float32)
    for G in (DV, H * DV):
        for nbg in (False, True):
            y = m_out(o, z, w, G, nbg)
            yr = ref.output_gate(o, z, w, G, norm_before_gate=nbg)
            form = "RMSNorm(o)*w*silu(z)" if nbg else "RMSNorm(o*silu(z))*w [mamba2]"
            cmp(f"out gate T=256 G={G} {form}", [("y", y, yr)])


def metal_core(P, prm, cache=None):
    """Full post-projection GDP pipeline on Metal: conv -> gates -> recurrence -> out gate."""
    cache = cache or {}
    T = P["qp"].shape[0]
    x = np.concatenate([P["qp"], P["kp"], P["vp"]], 1)
    w = np.concatenate([prm["q_conv"], prm["k_conv"], prm["v_conv"]], 0)
    y, cs = m_conv(x, w, cache.get("cs"))
    # conv / gates outputs go to the recurrence as-is: native head-major (h n d) / (h n)
    q = y[:, :ref.C_Q].reshape(T, H, DK)
    k = y[:, ref.C_Q:ref.C_Q + ref.C_K].reshape(T, H, NH, DK)
    v = y[:, ref.C_Q + ref.C_K:].reshape(T, H, NH, DV)
    beta, g = m_gates(P["bp"], P["ap"], prm["A_log"], prm["dt_bias"], native=True)
    o, S = m_rec(q, k, v, beta, g, cache.get("S"), native=True)
    return m_out(o.reshape(T, -1), P["zp"], prm["o_norm"]), {"cs": cs, "S": S}


def test_pipeline(rng):
    T = 64
    prm = ref.synth_params(rng)
    P = ref.synth_projected(rng, T)
    yr, _ = ref.gdp_core(**P, prm=prm)
    y, _ = metal_core(P, prm)
    cmp("full pipeline T=64 (conv->gates->recurrence->mamba2 gate) vs gdp_core", [("y", y, yr)])
    y_old, _ = ref.gdp_core(**P, prm=prm, layout="nhd")
    n_old, _ = rel(y, y_old)
    check("pipeline negative control: old (n h d)/(n h) channel reading is detected",
          n_old > 100 * REL_TOL, f"vs gdp_core(layout='nhd') {n_old:.2e} "
          f"(must exceed {100 * REL_TOL:.0e})")

    # prefill 48, decode 4 x 1 token, prefill 12 (all state on device-side buffers)
    ys, cache = [], None
    for a, b in ((0, 48), (48, 49), (49, 50), (50, 51), (51, 52), (52, 64)):
        yc, cache = metal_core({kk: vv[a:b] for kk, vv in P.items()}, prm, cache)
        ys.append(yc)
    cmp("pipeline prefill(48)+4x decode(1)+prefill(12) == reference one-shot",
        [("y", np.concatenate(ys), yr)])

    t0 = 40
    P2 = {kk: vv.copy() for kk, vv in P.items()}
    for kk in P2:
        P2[kk][t0 + 1:] = rng.standard_normal(P2[kk][t0 + 1:].shape).astype(np.float32)
    y2, _ = metal_core(P2, prm)
    check("pipeline causality on Metal: y[<=t0] bitwise unchanged when all inputs[>t0] change",
          np.array_equal(y[:t0 + 1], y2[:t0 + 1]) and not np.array_equal(y[t0 + 1:], y2[t0 + 1:]),
          f"t0={t0}")


def bench(rng):
    for T in (1, 64, 256):
        q, k, v, beta, g = ref.synth_core_inputs(rng, T)
        for cps in (1, 2, 4):
            m_rec(q, k, v, beta, g, cps=cps, iters=30 if T == 256 else 100)
        if T == 64:
            m_rec(q, k, v, beta, g, cps=2, sg=2, iters=100)
            m_rec(q, k, v, beta, g, cps=2, kind="bf16", iters=100)
    C = ref.C_Q + ref.C_K + ref.C_V
    w = rng.standard_normal((C, 4)).astype(np.float32)
    for T in (1, 64):
        m_conv(rng.standard_normal((T, C)).astype(np.float32), w, iters=100,
               label="gdp_conv_silu C=16896")
        m_gates(rng.standard_normal((T, NH * H)), rng.standard_normal((T, H)),
                np.zeros(H), np.zeros(H), iters=100)
        for G in (DV, H * DV):
            m_out(rng.standard_normal((T, H * DV)), rng.standard_normal((T, H * DV)),
                  np.ones(H * DV), G, iters=100)


def main():
    global LIB
    print("== reference property selftests (numpy, fp64) ==")
    for r in ref.selftest(verbose=True):
        results.append(("ref: " + r[0], r[1], r[2]))
    LIB = build()
    print("\n== Metal vs reference ==")
    rng = np.random.default_rng(20261217)
    test_conv(rng)
    test_gates(rng)
    test_recurrence(rng)
    test_out_gate(rng)
    test_pipeline(rng)

    bench(rng)
    print("\nTimings (GPU time from MTLCommandBuffer GPUStart/EndTime, synthetic data, "
          "cache-warm; 'batched' = back-to-back dispatches in one command buffer):")
    print(f"  {'kernel':<34} {'T':>4} {'cb median us':>13} {'batched us':>11} "
          f"{'us/token':>9} {'GB/s':>7}")
    for lab, T, t in timings:
        print(f"  {lab:<34} {T:>4} {t['cb_median_us']:>13.2f} {t['batched_avg_us']:>11.2f} "
              f"{t['batched_avg_us'] / T:>9.3f} {t['batched_GBps']:>7.1f}")
    if timings:
        print(f"  device: {timings[0][2]['device']}, compile: {timings[0][2]['compile']}")

    nfail = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - nfail}/{len(results)} checks passed")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
