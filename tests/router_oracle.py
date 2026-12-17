#!/usr/bin/env python3
"""Std-only Python oracle for the MoE router (NORMALIZED_SIGMOID, score-space bias).

Writes a golden file that tests/test_router_arena.cpp replays against the C++
router. Synthetic data only: no weights are read. Math is float64. The C++
side runs in float32, so the oracle records the selection margin and rerolls a
case whenever float32 rounding could flip its top-k.

Routing math (see REPORT-router.md, section "Routing math"):
    s_i      = sigmoid(logit_i)                    unbiased affinity, (0, 1)
    sel_i    = s_i + b_i                           bias in SCORE space
    topk     = k largest sel_i (ties -> lower expert id first)
    w_i      = s_i / sum_{j in topk} s_j           renorm over the selected k, unbiased s
    (selection/weights above verified against the reference: REPORT-crosscheck.md)
    combine  (not exercised here): latent MoE, see src/core/router.hpp
    r        = routed_scale * sum_i w_i * E_i(down_proj u)   scale BEFORE the latent RMSNorm
    out      = shared(ffn input) + up_proj(rmsnorm(r))       shared expert weight 1, ungated

Golden file format (whitespace-separated tokens, one record per case):
    case <name> mode=<logits|gate> n=<n_experts> k=<k> dim=<dim> tol=<abs tol> margin=<m>
    logits <n hex u16 bf16 words>            (mode=logits)
    gate <n*dim hex u16 bf16 words>          (mode=gate, row-major [n, dim])
    x <dim hex u32 f32 words>                (mode=gate)
    bias <n hex u32 f32 words>
    ids <k ints>                             (selection order: biased score desc, id asc)
    w <k floats>
    end
"""
import argparse
import math
import random
import struct


# ---- bit-exact float helpers -------------------------------------------------

def f32(v):
    """Round a Python float to the nearest float32 value."""
    return struct.unpack("<f", struct.pack("<f", v))[0]


def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", v))[0]


def bf16_bits(v):
    """float -> bf16 bits, round-to-nearest-even (same as the C++ f32_to_bf16)."""
    b = f32_bits(f32(v))
    if (b & 0x7F800000) == 0x7F800000 and (b & 0x007FFFFF):  # NaN: keep quiet NaN
        return ((b >> 16) | 0x0040) & 0xFFFF
    lsb = (b >> 16) & 1
    return ((b + 0x7FFF + lsb) >> 16) & 0xFFFF


def bf16_val(h):
    return struct.unpack("<f", struct.pack("<I", (h & 0xFFFF) << 16))[0]


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


# ---- router reference --------------------------------------------------------

def route(logits, bias, k):
    """Return (ids, weights, margin). logits / bias: lists of floats (exact values)."""
    n = len(logits)
    s = [sigmoid(v) for v in logits]
    sel = [s[i] + bias[i] for i in range(n)]
    order = sorted(range(n), key=lambda i: (-sel[i], i))
    ids = order[:k]
    denom = sum(s[i] for i in ids)
    w = [s[i] / denom for i in ids] if denom > 0 else [1.0 / k] * k
    # margin = smallest NONZERO gap that float32 rounding could flip: the boundary
    # (k-th vs k+1-th) and every adjacent pair inside the ordered top-k. Exact
    # ties (gap 0, identical inputs) are resolved identically on both sides by
    # the lower-id rule, so they are allowed; near-ties are rerolled.
    gaps = [sel[order[j]] - sel[order[j + 1]] for j in range(min(k, n - 1))]
    gaps = [g for g in gaps if g > 0]
    margin = min(gaps) if gaps else math.inf
    return ids, w, margin


# ---- case generation ----------------------------------------------------------

def emit(out, name, mode, n, k, dim, tol, logits_bits=None, gate_bits=None, x_bits=None,
         bias_bits=None):
    bias = [struct.unpack("<f", struct.pack("<I", b))[0] for b in bias_bits]
    if mode == "logits":
        logits = [bf16_val(h) for h in logits_bits]
    else:
        x = [struct.unpack("<f", struct.pack("<I", b))[0] for b in x_bits]
        logits = []
        for e in range(n):
            row = gate_bits[e * dim:(e + 1) * dim]
            logits.append(math.fsum(bf16_val(row[d]) * x[d] for d in range(dim)))
    ids, w, margin = route(logits, bias, k)
    out.append(f"case {name} mode={mode} n={n} k={k} dim={dim} tol={tol:.3g} margin={margin:.9g}")
    if mode == "logits":
        out.append("logits " + " ".join(f"{h:04x}" for h in logits_bits))
    else:
        out.append("gate " + " ".join(f"{h:04x}" for h in gate_bits))
        out.append("x " + " ".join(f"{b:08x}" for b in x_bits))
    out.append("bias " + " ".join(f"{b:08x}" for b in bias_bits))
    out.append("ids " + " ".join(str(i) for i in ids))
    out.append("w " + " ".join(f"{v:.9g}" for v in w))
    out.append("end")
    return ids, w, margin


def logits_case(out, rng, name, n, k, logit_fn, bias_fn, min_margin, tol=2e-6, tries=200):
    """Random bf16 logits; reroll until the top-k order is robust to f32 rounding."""
    for _ in range(tries):
        lb = [bf16_bits(logit_fn(rng, i)) for i in range(n)]
        bb = [f32_bits(f32(bias_fn(rng, i))) for i in range(n)]
        logits = [bf16_val(h) for h in lb]
        bias = [struct.unpack("<f", struct.pack("<I", b))[0] for b in bb]
        _, _, margin = route(logits, bias, k)
        if margin >= min_margin:
            return emit(out, name, "logits", n, k, 0, tol, logits_bits=lb, bias_bits=bb)
    raise SystemExit(f"could not draw a robust case for {name}")


def gate_case(out, rng, name, n, k, dim, min_margin=2e-4, tol=2e-5, tries=200):
    gate = [bf16_bits(rng.gauss(0.0, 1.0 / math.sqrt(dim))) for _ in range(n * dim)]
    bb = [f32_bits(f32(rng.gauss(0.0, 0.02))) for _ in range(n)]
    for _ in range(tries):
        xb = [f32_bits(f32(rng.gauss(0.0, 1.5))) for _ in range(dim)]
        # cheap pre-check of the margin before emitting
        x = [struct.unpack("<f", struct.pack("<I", b))[0] for b in xb]
        logits = [math.fsum(bf16_val(gate[e * dim + d]) * x[d] for d in range(dim)) for e in range(n)]
        bias = [struct.unpack("<f", struct.pack("<I", b))[0] for b in bb]
        _, _, margin = route(logits, bias, k)
        if margin >= min_margin:
            return emit(out, name, "gate", n, k, dim, tol, gate_bits=gate, x_bits=xb, bias_bits=bb)
    raise SystemExit(f"could not draw a robust case for {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261217)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = []
    N, K = 512, 10

    # 1. typical: gaussian logits, small score-space biases
    logits_case(out, rng, "random_bias", N, K,
                lambda r, i: r.gauss(0.0, 2.0), lambda r, i: r.gauss(0.0, 0.05), 1e-5)
    # 2. zero bias: plain top-k of sigmoid(logits) == top-k of logits
    logits_case(out, rng, "zero_bias", N, K,
                lambda r, i: r.gauss(0.0, 2.0), lambda r, i: 0.0, 1e-5)
    # 3. bias decides the selection: experts 500..509 get the lowest logits and a
    #    +2.0 score-space bias (> any sigmoid gap); weights must use the UNBIASED s.
    logits_case(out, rng, "bias_forces_low_experts", N, K,
                lambda r, i: -6.0 + r.random() if 500 <= i < 510 else r.gauss(1.0, 1.0),
                lambda r, i: 2.0 if 500 <= i < 510 else 0.0, 1e-6)
    # 4. exact ties (coarse logits, zero bias): tie-break must be lower id first
    logits_case(out, rng, "exact_ties", N, K,
                lambda r, i: float(r.randint(0, 3)), lambda r, i: 0.0, 1e-6)
    # 5. saturation: |logit| up to 40 -> many s_i round to 1.0 in f32 and f64
    logits_case(out, rng, "saturated", N, K,
                lambda r, i: 40.0 if i in (7, 77, 177) else r.gauss(-4.0, 3.0),
                lambda r, i: 0.0, 1e-6)
    # 6. k variants
    logits_case(out, rng, "k1", N, 1,
                lambda r, i: r.gauss(0.0, 2.0), lambda r, i: r.gauss(0.0, 0.05), 1e-5)
    logits_case(out, rng, "k_all", 64, 64,
                lambda r, i: r.gauss(0.0, 2.0), lambda r, i: 0.0, 1e-6)
    # 7. full path: BF16 gate.weight [n, dim] @ f32 hidden -> logits -> select
    gate_case(out, rng, "gate_dim64", N, K, 64)
    gate_case(out, rng, "gate_dim3072_real_shape", N, K, 3072)

    with open(a.out, "w") as f:
        f.write("\n".join(out) + "\n")
    n_cases = sum(1 for line in out if line.startswith("case "))
    print(f"router_oracle: wrote {n_cases} cases to {a.out}")


if __name__ == "__main__":
    main()
