"""DSA sparse-attention layer: numpy reference (Mistral 5 Nano / NemoChonk, ML5 schema).

SYNTHETIC DATA ONLY. Nothing here opens a checkpoint, manifest or params file.

Semantics (fork = github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca8; file:line in
REPORT-dsa.md). Post-projection view of one DSA block, for query positions t:

  main KV append      k_t, v_t in R^256 -> one row in each of two planes (K plane, V plane),
                      layout owned by src/core/kvcache.hpp ("DSA main KV contract") with the
                      row codec of src/core/cpu_ops.cpp kv_plane_encode: a 264-byte plane row
                      = [256 e4m3 codes | fp32 scale group 0 | fp32 scale group 1] (LE, scales
                      at bytes 256, 260); token p's row at byte p * 264 of its plane. One
                      power-of-two scale per 128 values: s = 2^ceil(log2(max(amax, floor) /
                      448)), e4m3 = RNE(clamp(x/s)).
  indexer K append    kI_t in R^128 -> LayerNorm(kI)*w + b (eps 1e-6) -> bf16 -> e4m3 with one
                      power-of-two scale per token (132 bytes/token).
  indexer Q           qI_t in R^{4 x 128}: per (t, head) power-of-two scale, e4m3 values;
                      head weight w'_{t,h} = (w_{t,h} * qscale_{t,h}) * (128^-1/2 * 4^-1/2).
  indexer logits      I[t, s] = sum_h w'_{t,h} * relu(q8_{t,h} . k8_s * kscale_s),  s <= t
                      (causal, self included); s > t is -inf.
  selection           top-k (k = 2048) positions per query over s in [0, t]. When t+1 <= k
                      every visible key is selected. Ties at the k-th value: lower index wins
                      (parameter `tie`, the fork leaves ties implementation-defined).
                      Output layout here: ascending positions, -1 padded to k.
  main attention      16 query heads x 256, one shared K/V head (MQA), NoPE (no RoPE),
                      scale 256^-1/2, softmax over the selected keys only; empty set -> 0.

The fp8 format is OCP e4m3fn (bias 7, max 448, no inf, 0x7F/0xFF NaN, subnormals 2^-9 step).
"""

from __future__ import annotations

import math
import struct

import numpy as np

# ------------------------------------------------------------------ model constants
HQ, D = 16, 256            # main attention: query heads, head dim (q dim 4096)
HI, DI = 4, 128            # indexer heads, indexer head dim
TOPK = 2048
GROUP = 128                # fp8 scale group (main KV and indexer)
PLANE_ROW = D + 4 * (D // GROUP)  # 264 = DsaDims::kv_plane_row_bytes() (src/core/cpu_ops.hpp)
FP8_MAX = 448.0
INDEXER_EPS = 1e-6
SM_SCALE = D ** -0.5
WEIGHTS_SCALE = DI ** -0.5 * HI ** -0.5


# ------------------------------------------------------------------ fp8 e4m3fn
def fp8_e4m3_table() -> np.ndarray:
    """Value of every byte code, from the bit definition (independent of the encoder).
    NaN codes (0x7F, 0xFF) map to NaN."""
    vals = np.empty(256, np.float64)
    for b in range(256):
        s, e, m = b >> 7, (b >> 3) & 0xF, b & 7
        if e == 0xF and m == 7:
            vals[b] = np.nan
            continue
        mag = m * 2.0 ** -9 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        vals[b] = -mag if s else mag
    return vals


_TABLE32 = fp8_e4m3_table().astype(np.float32)


def fp8_e4m3_decode(b: np.ndarray) -> np.ndarray:
    """uint8 codes -> float32 (exact: every e4m3 value is an fp32/fp16 value)."""
    return _TABLE32[np.asarray(b, np.uint8)]


def fp8_e4m3_encode(x: np.ndarray) -> np.ndarray:
    """float32 -> e4m3fn codes, round-to-nearest-even, saturating to +-448 (satfinite, as
    the fork clamps to [-448, 448] before the cast). Bit-level emulation:
      |x| <  2^-6 (subnormal): code = rint(|x| * 2^9)          (rint = half-to-even)
      |x| >= 2^-6 (normal):    RNE the fp32 mantissa 23 -> 3 bits, rebias exponent 127 -> 7.
    Signed zero is kept (-0.0 -> 0x80). NaN -> 0x7F | sign."""
    x = np.asarray(x, np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    sign = ((u >> 24) & 0x80).astype(np.uint8)
    a = np.minimum(np.abs(x), np.float32(FP8_MAX))
    sub = a < np.float32(2.0 ** -6)
    q_sub = np.rint(a.astype(np.float64) * 512.0)
    au = a.view(np.uint32).astype(np.uint64)
    r = (au + 0x7FFFF + ((au >> 20) & 1)) & ~np.uint64(0xFFFFF)
    e = (r >> 23).astype(np.int64) - 127 + 7
    m = ((r >> 20) & 7).astype(np.int64)
    q_norm = np.where(sub, 0, (e << 3) | m)
    code = np.where(sub, q_sub.astype(np.int64), q_norm).astype(np.uint8) | sign
    return np.where(np.isnan(x), np.uint8(0x7F) | sign, code).astype(np.uint8)


def fp8_e4m3_encode_oracle(x: np.ndarray) -> np.ndarray:
    """Independent RNE oracle: nearest finite table value, exact ties -> even code
    (mantissa LSB 0), saturating. O(n log n) search, for tests only."""
    x = np.asarray(x, np.float64).ravel()
    tab = fp8_e4m3_table()
    pos_codes = np.arange(0x7F)                    # 0x00..0x7E: 0 .. 448, increasing
    pos_vals = tab[pos_codes]
    a = np.minimum(np.abs(x), FP8_MAX)
    hi = np.clip(np.searchsorted(pos_vals, a, side="left"), 0, len(pos_vals) - 1)
    lo = np.clip(hi - 1, 0, None)
    dlo, dhi = a - pos_vals[lo], pos_vals[hi] - a
    pick = np.where(dlo < dhi, lo, np.where(dhi < dlo, hi, np.where(lo % 2 == 0, lo, hi)))
    pick = np.where(a == pos_vals[hi], hi, pick)
    neg = np.signbit(x)
    return (pos_codes[pick] | (neg.astype(np.int64) << 7)).astype(np.uint8)


def pow2_scale(amax, floor: float = 0.0) -> np.ndarray:
    """Fork `_ue8m0_scale_from_amax` / `_write_fp8_rows_kernel`: s = fp32(max(amax,floor)/448)
    rounded UP to a power of two by bit arithmetic ((bits + 0x7FFFFF) & 0x7F800000).
    amax == 0 -> s = 0 (and the quantizer multiplies by 0)."""
    amax = np.maximum(np.asarray(amax, np.float32), np.float32(floor))
    s = (amax / np.float32(FP8_MAX)).astype(np.float32)
    b = (s.view(np.uint32).astype(np.uint64) + 0x7FFFFF) & 0x7F800000
    return b.astype(np.uint32).view(np.float32)


def quantize_groups(x: np.ndarray, group: int = GROUP, floor: float = 0.0):
    """x [..., n] float32 -> (codes uint8 [..., n], scales float32 [..., n // group])."""
    x = np.asarray(x, np.float32)
    g = x.reshape(*x.shape[:-1], x.shape[-1] // group, group)
    s = pow2_scale(np.abs(g).max(-1), floor)
    with np.errstate(divide="ignore"):
        qs = np.where(s == 0, np.float32(0), (np.float32(1) / s)).astype(np.float32)
    y = np.clip(g * qs[..., None], -FP8_MAX, FP8_MAX).astype(np.float32)
    return fp8_e4m3_encode(y).reshape(x.shape), s


def dequantize_groups(codes: np.ndarray, scales: np.ndarray, group: int = GROUP) -> np.ndarray:
    v = fp8_e4m3_decode(codes)
    g = v.reshape(*v.shape[:-1], v.shape[-1] // group, group) * scales[..., None]
    return g.reshape(v.shape).astype(np.float32)


def bf16_round(x: np.ndarray) -> np.ndarray:
    """float32 -> bf16 (RNE) -> float32."""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return r.view(np.float32)


# ------------------------------------------------------------------ caches
def kv_plane_encode(x: np.ndarray, scale_floor: float = 0.0) -> np.ndarray:
    """x [T, 256] -> [T, 264] uint8 plane rows [codes(256) | fp32 LE scale g0 | g1]
    (cpu_ops.cpp kv_plane_encode). The fork passes amax_floor = 448 *
    dsa.fp8_kv_cache_scale_floor; `scale_floor` is that config value."""
    codes, s = quantize_groups(x, floor=FP8_MAX * scale_floor)
    rows = np.empty((x.shape[0], PLANE_ROW), np.uint8)
    rows[:, :D] = codes
    rows[:, D:] = s.astype("<f4").view(np.uint8)
    return rows


def kv_plane_decode(rows: np.ndarray) -> np.ndarray:
    """[T, 264] plane rows -> float32 [T, 256] (exact dequantization)."""
    return dequantize_groups(rows[:, :D], kv_plane_scales(rows))


def kv_plane_scales(rows: np.ndarray) -> np.ndarray:
    """[T, 264] plane rows -> fp32 scales [T, 2]."""
    return np.ascontiguousarray(rows[:, D:]).view("<f4").astype(np.float32)


def kv_planes_encode(k: np.ndarray, v: np.ndarray, scale_floor: float = 0.0):
    """k, v [T, 256] -> (kplane, vplane), each [T, 264] uint8."""
    return kv_plane_encode(k, scale_floor), kv_plane_encode(v, scale_floor)


def kv_planes_decode(kplane: np.ndarray, vplane: np.ndarray):
    """(kplane, vplane) [T, 264] -> (k, v) float32 [T, 256]."""
    return kv_plane_decode(kplane), kv_plane_decode(vplane)


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = INDEXER_EPS):
    x = np.asarray(x, np.float64)
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def indexer_k_encode(k_raw, ln_w, ln_b, eps=INDEXER_EPS, bf16=True, norm=True,
                     amax_floor=0.0):
    """Fork `_fused_indexer_k_norm_cache_kernel`: LayerNorm -> cast to the activation
    dtype (bf16) -> fp8 with one pow2 scale per token. Returns (codes [T,128], scales [T])."""
    k = layer_norm(k_raw, ln_w, ln_b, eps).astype(np.float32) if norm else \
        np.asarray(k_raw, np.float32)
    if bf16:
        k = bf16_round(k)
    codes, s = quantize_groups(k, DI, amax_floor)
    return codes, s[:, 0]


def indexer_q_quant(q: np.ndarray, w: np.ndarray, weights_scale: float = WEIGHTS_SCALE,
                    amax_floor: float = 0.0):
    """Fork `_fused_indexer_q_quant_scale_kernel`. q [C, 4, 128], w [C, 4] (raw weights_proj
    output). Returns (q8 values float32 [C,4,128] (unscaled e4m3 values), w' [C,4])."""
    codes, s = quantize_groups(q, DI, amax_floor)          # s [C, 4, 1]
    s = s[..., 0]
    wp = ((np.asarray(w, np.float32) * s).astype(np.float32) *
          np.float32(weights_scale)).astype(np.float32)
    return fp8_e4m3_decode(codes), wp


def indexer_scores(q8, wp, kcodes, kscale, pos0: int):
    """Exact (fp64) indexer logits. q8 [C,4,128] e4m3 values, wp [C,4], kcodes [N,128],
    kscale [N]. Query c sits at absolute position pos0 + c and sees keys s <= pos0 + c.
    Returns float64 [C, N] with -inf on masked entries. fp8 x fp8 products are exact and a
    128-term sum of them fits in 53 bits, so the dot products are exact here."""
    k8 = fp8_e4m3_decode(kcodes).astype(np.float64)
    dots = np.einsum("chd,nd->chn", q8.astype(np.float64), k8) * kscale.astype(np.float64)
    logits = (np.maximum(dots, 0.0) * wp.astype(np.float64)[..., None]).sum(1)
    C, N = logits.shape
    t = pos0 + np.arange(C)[:, None]
    return np.where(np.arange(N)[None, :] <= t, logits, -np.inf)


def topk_select(scores_row: np.ndarray, n: int, k: int, tie: str = "low") -> np.ndarray:
    """Top-k of scores_row[:n] -> ascending positions, -1 padded to k. n <= k selects all.
    Ordering key: score descending; equal scores -> lower index first (tie="low") or
    higher index first (tie="high"). -0.0 == +0.0. NaN ranks above everything (torch.topk)."""
    out = np.full(k, -1, np.int32)
    if n <= k:
        out[:n] = np.arange(n)
        return out
    x = np.asarray(scores_row[:n], np.float64)
    key = np.where(np.isnan(x), np.inf, x) + 0.0
    nanfirst = np.isnan(x)
    idx = np.arange(n)
    order = np.lexsort((idx if tie == "low" else -idx, -key, ~nanfirst))
    out[:] = np.sort(order[:k])
    return out


def topk_rows(scores: np.ndarray, pos0: int, k: int, tie: str = "low") -> np.ndarray:
    return np.stack([topk_select(scores[c], pos0 + c + 1, k, tie) for c in range(len(scores))])


# ------------------------------------------------------------------ attention
def sparse_mqa(q, kd, vd, idx, pos0: int, sm_scale: float = SM_SCALE):
    """q [C,16,256]; kd, vd [N,256] dequantized cache; idx [C,k] (-1 padded). fp64.
    Entries < 0 or > t are ignored (fork masks -1 / out-of-range). Empty set -> 0."""
    C = q.shape[0]
    out = np.zeros((C, HQ, D))
    for c in range(C):
        t = pos0 + c
        sel = idx[c][(idx[c] >= 0) & (idx[c] <= t)]
        if sel.size == 0:
            continue
        s = np.einsum("hd,nd->hn", q[c].astype(np.float64), kd[sel].astype(np.float64))
        s *= sm_scale
        p = np.exp(s - s.max(1, keepdims=True))
        out[c] = (p / p.sum(1, keepdims=True)) @ vd[sel].astype(np.float64)
    return out


def masked_dense_mqa(q, kd, vd, mask, sm_scale: float = SM_SCALE):
    """Full attention over all N keys with a boolean mask [C, N] (independent of idx
    plumbing): -inf outside the mask, one dense softmax per (query, head)."""
    s = np.einsum("chd,nd->chn", q.astype(np.float64), kd.astype(np.float64)) * sm_scale
    s = np.where(mask[:, None, :], s, -np.inf)
    m = s.max(-1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    p = np.exp(s - m)
    den = p.sum(-1, keepdims=True)
    return np.where(den > 0, (p @ vd.astype(np.float64)) / np.where(den > 0, den, 1), 0.0)


def idx_to_mask(idx, N):
    mask = np.zeros((idx.shape[0], N), bool)
    for c in range(idx.shape[0]):
        sel = idx[c][idx[c] >= 0]
        mask[c, sel] = True
    return mask


# ------------------------------------------------------------------ layer plan (sharing)
_MIXERS = {"M": "gdp", "*": "dsa"}
_FFNS = "-E"


def layer_plan(pattern: str, sharing: str | None):
    """Reproduces the fork's ML5 resolution of `dsa.sharing` (configs/mistral.py:618-634,
    common/layer_pattern.py:99-113, model.py:380-391, sparse_mqa.py:769-778).

    `pattern`: hybrid_layer_pattern, one char per SUBLAYER (M = GDP mixer, * = DSA mixer,
    - / E = FFN of the preceding mixer). `sharing`: comma list of "full"/"shared"/"off",
    one per SUBLAYER (or a divisor-length repeating unit). Values at FFN positions are
    dropped; each mixer block gets the mode at its own sublayer position.

    Returns one dict per mixer block: kind, mode, has_indexer, sparse,
    index_source (block whose indexer last wrote the shared top-k buffer, or None).
    Runtime truth in the fork: every DSA block is a MistralSparseMQAAttention reading the
    one model-wide topk_indices_buffer; it runs its own indexer iff mode == "full"
    ("F"). "shared" ("S") and "off" ("D") blocks both run without an indexer and read
    whatever the closest preceding indexer block wrote (`use_sparse` only sizes the buffer).
    """
    n = len(pattern)
    if sharing is None:
        modes = ["full" if ch == "*" else "off" for ch in pattern]
    else:
        vals = sharing.split(",")
        if len(vals) == n:
            modes = list(vals)
        elif len(vals) == 1 or n % len(vals) == 0:
            modes = vals * (n // len(vals))
        else:
            raise ValueError(f"cannot expand sharing of length {len(vals)} to {n}")
    plan, last_indexer = [], None
    for i, ch in enumerate(pattern):
        if ch in _FFNS:
            if not plan or plan[-1].get("ffn"):
                raise ValueError(f"FFN {ch!r} at {i} without a preceding mixer")
            plan[-1]["ffn"] = ch
            continue
        if ch not in _MIXERS:
            raise ValueError(f"unexpected {ch!r} at {i}")
        mode = modes[i]
        if mode not in ("full", "shared", "off"):
            raise ValueError(f"unknown sharing mode {mode!r}")
        blk = {"block": len(plan), "sublayer": i, "kind": _MIXERS[ch], "mode": mode,
               "ffn": None}
        if ch == "*":
            blk["has_indexer"] = mode == "full"
            blk["sparse"] = mode in ("full", "shared")   # fork use_sparse (buffer sizing)
            if blk["has_indexer"]:
                last_indexer = blk["block"]
            blk["index_source"] = last_indexer
        else:
            blk.update(has_indexer=False, sparse=False, index_source=None)
        plan.append(blk)
    return plan


# ------------------------------------------------------------------ full DSA core
def dsa_core(q, kv_k, kv_v, qI, wI, kI, ln_w, ln_b, k: int = TOPK, tie: str = "low",
             bf16_index_k: bool = True, prefix=None):
    """Post-projection DSA block over a chunk of C tokens appended after `prefix`
    (dict with kp/vp K/V plane rows [P,264], kc indexer codes [P,128], ks indexer scales
    [P]) -> (out [C,16,256] fp64,
    new cache dict, idx [C,k], scores). All quantization as the fork; attention fp64."""
    P = 0 if prefix is None else prefix["kp"].shape[0]
    kp, vp = kv_planes_encode(kv_k, kv_v)
    kc, ks = indexer_k_encode(kI, ln_w, ln_b, bf16=bf16_index_k)
    if prefix is not None:
        kp = np.concatenate([prefix["kp"], kp])
        vp = np.concatenate([prefix["vp"], vp])
        kc = np.concatenate([prefix["kc"], kc])
        ks = np.concatenate([prefix["ks"], ks])
    q8, wp = indexer_q_quant(qI, wI)
    scores = indexer_scores(q8, wp, kc, ks, P)
    idx = topk_rows(scores, P, k, tie)
    kd, vd = kv_planes_decode(kp, vp)
    out = sparse_mqa(q, kd, vd, idx, P)
    return out, {"kp": kp, "vp": vp, "kc": kc, "ks": ks}, idx, scores


def synth_inputs(rng, C, scale_kv=1.0):
    """Synthetic post-projection activations for C tokens (no weights involved)."""
    return dict(
        q=rng.standard_normal((C, HQ, D)).astype(np.float32) * 2.0,
        kv_k=(rng.standard_normal((C, D)) * scale_kv).astype(np.float32),
        kv_v=(rng.standard_normal((C, D)) * scale_kv).astype(np.float32),
        qI=rng.standard_normal((C, HI, DI)).astype(np.float32),
        wI=rng.standard_normal((C, HI)).astype(np.float32),
        kI=(rng.standard_normal((C, DI)) * 3 + 0.5).astype(np.float32),
    )


def synth_ln(rng):
    return ((1 + 0.1 * rng.standard_normal(DI)).astype(np.float32),
            (0.05 * rng.standard_normal(DI)).astype(np.float32))


# ------------------------------------------------------------------ selftests
def selftest(verbose=True):
    res = []

    def rep(name, ok, detail):
        res.append((name, bool(ok), detail))
        if verbose:
            print(f"[{'PASS' if ok else 'FAIL'}] ref: {name}: {detail}", flush=True)

    rng = np.random.default_rng(1217)

    # 1. table: 254 finite codes, symmetric, positive half strictly increasing, max 448
    tab = fp8_e4m3_table()
    fin = np.isfinite(tab)
    pos = tab[:0x7F]
    rep("e4m3 table from bit definition",
        fin.sum() == 254 and np.all(np.diff(pos) > 0) and pos[-1] == 448 and
        pos[1] == 2.0 ** -9 and pos[8] == 2.0 ** -6 and np.all(tab[0x80:0xFF] == -pos),
        "254 finite codes, max 448, min subnormal 2^-9, min normal 2^-6, monotone, symmetric")

    # 2. encoder == independent nearest-even oracle: every code value, every midpoint
    #    (exact ties), midpoint +- 1 ulp, random log-uniform values, saturation.
    mids = (pos[:-1] + pos[1:]) / 2
    m32 = mids.astype(np.float32)
    samples = np.concatenate([
        pos, mids, np.nextafter(m32, np.float32(0)), np.nextafter(m32, np.float32(1e9)),
        np.exp(rng.uniform(np.log(2.0 ** -12), np.log(500.0), 200000)),
        [0.0, 448.0, 449.0, 464.0, 480.0, 1e6, 2.0 ** -10, 2.0 ** -10 * 1.0000001]])
    samples = samples.astype(np.float32)
    samples = np.concatenate([samples, -samples])
    enc, orc = fp8_e4m3_encode(samples), fp8_e4m3_encode_oracle(samples)
    rep("e4m3 RNE encoder == nearest-even oracle", np.array_equal(enc, orc),
        f"{samples.size} samples incl. all {mids.size * 2} exact midpoints (+-), "
        f"midpoint+-1ulp, saturation; mismatches {np.count_nonzero(enc != orc)}")
    rt = fp8_e4m3_decode(fp8_e4m3_encode(pos.astype(np.float32)))
    rep("e4m3 decode(encode(v)) == v for every finite code", np.array_equal(rt, pos), "exact")

    # 3. group quantization error bound vs float32: |x - x^| <= max(2^-4 |x|, 2^-10 s)
    #    (RNE half-ulp: 3 mantissa bits for normals, 2^-9 step * s for subnormals)
    x = (rng.standard_normal((512, 256)) * np.exp(rng.uniform(-8, 8, (512, 1)))).astype(np.float32)
    x[3] = 0
    x[4, :128] = 1e-30
    codes, s = quantize_groups(x)
    xd = dequantize_groups(codes, s)
    bound = np.maximum(2.0 ** -4 * np.abs(x), 2.0 ** -10 * np.repeat(s, 128, -1))
    err = np.abs(xd.astype(np.float64) - x)
    amax_ratio = np.abs(x).reshape(512, 2, 128).max(-1)[s > 0] / s[s > 0]
    rep("group fp8 quantization error bound vs float32",
        np.all(err <= bound) and np.all(xd[3] == 0) and np.all((amax_ratio > 224) & (amax_ratio <= 448)),
        f"max err/bound {np.max(err / np.where(bound > 0, bound, 1)):.3f}; amax/scale in "
        f"({amax_ratio.min():.1f}, {amax_ratio.max():.1f}] subset of (224, 448]; zero group -> 0")

    # 4. KV plane round trip: layout (codes, then LE fp32 scales at bytes 256/260) + exact
    #    dequantization of the codes
    k, v = x[:8], x[8:16]
    kp, vp = kv_planes_encode(k, v)
    kd, vd = kv_planes_decode(kp, vp)
    kq, ksq = quantize_groups(k)
    vq, vsq = quantize_groups(v)
    lay = (np.array_equal(kp[:, :256], kq) and np.array_equal(vp[:, :256], vq) and
           all(struct.unpack_from("<f", kp[i].tobytes(), 256 + 4 * g)[0] == ksq[i, g] and
               struct.unpack_from("<f", vp[i].tobytes(), 256 + 4 * g)[0] == vsq[i, g]
               for i in range(8) for g in range(2)))
    rep("KV planes: K row, V row = [256 codes | 2 x fp32 scales] = 264 B each, decode == dequantize_groups",
        kp.shape == (8, 264) and vp.shape == (8, 264) and PLANE_ROW == 264 and lay and
        np.array_equal(kd, dequantize_groups(kq, ksq)) and
        np.array_equal(vd, dequantize_groups(vq, vsq)), "exact; scales LE at bytes 256, 260")

    # 5. top-k vs argsort: random, heavy ties, k > n, signed zeros
    ok, ntest = True, 0
    for n, k_ in ((5000, 2048), (2048, 2048), (100, 2048), (3000, 7), (64, 64)):
        for kind in ("rand", "ties", "const", "zeros"):
            r = rng.standard_normal(n).astype(np.float32)
            if kind == "ties":
                r = np.round(r * 2) / 2
            elif kind == "const":
                r[:] = 1.5
            elif kind == "zeros":
                r = np.where(rng.random(n) < 0.5, np.float32(0.0), np.float32(-0.0))
                r[::97] = 1.0
            got = topk_select(r, n, k_)
            if n <= k_:
                exp = np.arange(n)
            else:
                exp = np.sort(np.argsort(-(r.astype(np.float64) + 0.0), kind="stable")[:k_])
            ok &= np.array_equal(got[:min(n, k_)], exp) and np.all(got[min(n, k_):] == -1)
            ntest += 1
    rep("top-k == stable argsort (ties -> lower index), k > n pads -1", ok,
        f"{ntest} rows: random / 0.5-quantized ties / all-equal / +-0 mixes, n in 64..5000")

    # 6. sparse MQA == dense attention masked to the selected set
    N, C = 300, 12
    q = rng.standard_normal((C, HQ, D)).astype(np.float32)
    kd = rng.standard_normal((N, D)).astype(np.float32)
    vd = rng.standard_normal((N, D)).astype(np.float32)
    pos0 = N - C
    idx = np.stack([np.sort(rng.choice(pos0 + c + 1, 40, replace=False)) for c in range(C)])
    idx = np.concatenate([idx, -np.ones((C, 8), np.int64)], 1)
    a = sparse_mqa(q, kd, vd, idx, pos0)
    b = masked_dense_mqa(q, kd, vd, idx_to_mask(idx, N))
    rep("sparse MQA == dense MQA masked to selected set (fp64)", np.abs(a - b).max() < 1e-12,
        f"max |d| {np.abs(a - b).max():.1e}")

    # 7. topk >= context: full DSA core == plain causal dense attention
    T = 64
    P = synth_inputs(rng, T)
    lw, lb = synth_ln(rng)
    out, cache, idx, _ = dsa_core(**P, ln_w=lw, ln_b=lb, k=T)
    kd, vd = kv_planes_decode(cache["kp"], cache["vp"])
    causal = np.tril(np.ones((T, T), bool))
    dense = masked_dense_mqa(P["q"], kd, vd, causal)
    rep("topk >= T: DSA == full causal attention", np.abs(out - dense).max() < 1e-12 and
        np.array_equal(idx, np.where(causal, np.arange(T), -1)),
        f"max |d| {np.abs(out - dense).max():.1e}; idx == [0..t] -1 padded")

    # 8. causality + chunked prefill == one-shot (k < T so selection is active)
    T, k_ = 96, 24
    P = synth_inputs(rng, T)
    out, _, idx, _ = dsa_core(**P, ln_w=lw, ln_b=lb, k=k_)
    t0 = 50
    P2 = {kk: vv.copy() for kk, vv in P.items()}
    for kk in P2:
        P2[kk][t0 + 1:] = rng.standard_normal(P2[kk][t0 + 1:].shape) * 5
    out2, _, _, _ = dsa_core(**P2, ln_w=lw, ln_b=lb, k=k_)
    o1, c1, _, _ = dsa_core(**{kk: vv[:60] for kk, vv in P.items()}, ln_w=lw, ln_b=lb, k=k_)
    o2, _, _, _ = dsa_core(**{kk: vv[60:] for kk, vv in P.items()}, ln_w=lw, ln_b=lb, k=k_,
                           prefix=c1)
    rep("causality (out[<=t0] invariant) and prefill(60)+chunk(36) == one-shot",
        np.array_equal(out[:t0 + 1], out2[:t0 + 1]) and not np.allclose(out[t0 + 1:], out2[t0 + 1:])
        and np.array_equal(np.concatenate([o1, o2]), out),
        f"t0={t0}, T={T}, k={k_}; mean selected/visible at t=T-1: {k_}/{T}")

    # 9. sharing plan (fork semantics)
    pat = "M-*EM-M-*E"
    plan = layer_plan(pat, "off,off,full,full,off,off,off,off,shared,shared")
    dsa_blocks = [b for b in plan if b["kind"] == "dsa"]
    plan2 = layer_plan(pat, "off,off,full,full,off,off,off,off,off,off")
    rep("sharing plan: full=own indexer, shared/off on DSA = reuse last indexer",
        len(plan) == 5 and [b["has_indexer"] for b in dsa_blocks] == [True, False] and
        dsa_blocks[1]["index_source"] == 1 and plan2[4]["index_source"] == 1 and
        not plan2[4]["sparse"] and plan[4]["sparse"] and
        layer_plan(pat, "off,full")[2]["has_indexer"] is False,
        "pattern M-*EM-M-*E -> 5 blocks; '*' with off still reads block 1's indices")
    return res


if __name__ == "__main__":
    r = selftest()
    nfail = sum(not ok for _, ok, _ in r)
    print(f"{len(r) - nfail}/{len(r)} reference selftests passed")
    raise SystemExit(1 if nfail else 0)
