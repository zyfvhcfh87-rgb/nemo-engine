"""DSA sparse attention: Metal kernels vs numpy reference + property checks + timing.

SYNTHETIC DATA ONLY: every tensor is generated with numpy. No checkpoint, weights,
manifest or params file is opened. Largest buffers (T = 65536 timing): main fp8 KV cache
2 planes (K, V) x 65536 x 264 B = 34.6 MB, indexer scores scratch 64 x 65536 x 4 B = 16.8 MB.
KV layout: the "DSA main KV contract" of src/core/kvcache.hpp (codec: dsa_ref.kv_plane_*).

Run:  make -C kernels/dsa test      (or: .venv/bin/python tests/test_dsa.py [--fast])
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DSA = os.path.join(ROOT, "kernels", "dsa")
sys.path.insert(0, DSA)
import dsa_ref as ref  # noqa: E402

BUILD = os.path.join(DSA, "build")
IO = os.path.join(BUILD, "io")
HARNESS = os.path.join(BUILD, "dsa_harness")
SRC = os.path.join(DSA, "dsa_kernels.metal")
METALLIB = os.path.join(BUILD, "dsa_kernels.metallib")
REL_TOL = 1e-5
HQ, D, HI, DI, PROW = ref.HQ, ref.D, ref.HI, ref.DI, ref.PLANE_ROW
LOG2E = 1.4426950408889634
SM_LOG2 = np.float32(ref.SM_SCALE * LOG2E)
MQA_THREADS = {"dsa_sparse_mqa": 512, "dsa_sparse_mqa_mma": 128}
MQA_DEFAULT = "dsa_sparse_mqa_mma"

results = []   # (name, ok, detail)
timings = []   # (label, info)
LIB = SRC


def check(name, ok, detail):
    results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def build():
    subprocess.run(["make", "-C", DSA, "all"], check=True, capture_output=True, text=True)
    r = subprocess.run(["make", "-C", DSA, "metallib"], capture_output=True, text=True)
    if r.returncode == 0 and os.path.exists(METALLIB):
        print("offline compile (xcrun -sdk macosx metal): OK")
        return METALLIB
    errs = [ln for ln in r.stderr.splitlines() if "error:" in ln and "make:" not in ln]
    print("offline compile (xcrun -sdk macosx metal): UNAVAILABLE ->", (errs or ["?"])[0].strip())
    print("  using runtime compile of dsa_kernels.metal (newLibraryWithSource, MathModeSafe)")
    return SRC


# --------------------------------------------------------------------------- plan runner
class Plan:
    """Buffers + ordered dispatches executed by one harness process / command buffer."""
    _ctr = 0

    def __init__(self):
        Plan._ctr += 1
        self.tag = f"p{Plan._ctr}"
        self.bufs, self.outs, self.steps, self.files = [], [], [], []

    def _path(self, s):
        os.makedirs(IO, exist_ok=True)
        p = os.path.join(IO, f"{self.tag}.{s}")
        self.files.append(p)
        return p

    def inp(self, arr, out=False):
        i = len(self.bufs)
        pin = self._path(f"{i}.in")
        np.ascontiguousarray(arr).tofile(pin)
        if out:
            pout = self._path(f"{i}.out")
            self.bufs.append({"io": [pin, pout]})
            self.outs.append((i, pout))
        else:
            self.bufs.append({"in": pin})
        return i

    def out(self, nbytes):
        i = len(self.bufs)
        pout = self._path(f"{i}.out")
        self.bufs.append({"out": pout, "nbytes": int(nbytes)})
        self.outs.append((i, pout))
        return i

    def scratch(self, nbytes):
        self.bufs.append({"scratch": int(nbytes)})
        return len(self.bufs) - 1

    def step(self, kernel, grid, tg, bind, params):
        pp = self._path(f"s{len(self.steps)}.params")
        with open(pp, "wb") as f:
            f.write(params)
        self.steps.append({"kernel": kernel, "grid": list(grid), "tg": list(tg),
                           "bind": list(bind), "params": pp})

    def run(self, iters=0, label=None):
        os.makedirs(IO, exist_ok=True)
        pj = self._path("plan.json")
        with open(pj, "w") as f:
            json.dump({"lib": LIB, "buffers": self.bufs, "steps": self.steps, "iters": iters}, f)
        r = subprocess.run([HARNESS, pj], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"harness failed: {r.stderr.strip()}")
        if iters:
            timings.append((label, json.loads(r.stdout.strip().splitlines()[-1])))
        data = {i: np.fromfile(p, np.uint8) for i, p in self.outs}
        for p in self.files:
            if os.path.exists(p):
                os.remove(p)
        return data

    # ---- kernel steps
    def kv_append(self, bk, bv, bkp, bvp, T, pos0, amax_floor=0.0):
        self.step("dsa_kv_append", (T, 1, 1), (128, 1, 1), [bk, bv, bkp, bvp],
                  struct.pack("<2If", T, pos0, amax_floor))

    def ik_append(self, bk, bw, bb, bkc, bks, T, pos0, bf16=True, norm=True, amax_floor=0.0):
        self.step("dsa_indexer_k_append", (T, 1, 1), (32, 1, 1), [bk, bw, bb, bkc, bks],
                  struct.pack("<2I2f2I", T, pos0, ref.INDEXER_EPS, amax_floor, int(bf16), int(norm)))

    def scores(self, bq, bw, bkc, bks, bsc, C, pos0, ld, qb=None, q_floor=0.0):
        qb = qb or (1 if C == 1 else 8)
        nkeys = pos0 + C
        self.step(f"dsa_indexer_scores_q{qb}", ((nkeys + 255) // 256, (C + qb - 1) // qb, 1),
                  (256, 1, 1), [bq, bw, bkc, bks, bsc],
                  struct.pack("<4I2f", C, pos0, nkeys, ld, ref.WEIGHTS_SCALE, q_floor))

    def topk(self, bsc, bidx, C, pos0, ld, K):
        self.step("dsa_topk", (C, 1, 1), (1024, 1, 1), [bsc, bidx], struct.pack("<4I", C, pos0, ld, K))

    def mqa(self, bq, bkp, bvp, bidx, bo, blse, T, pos0, K, nsplit=1, dense=False, kernel=None,
            split_keys=0, split_min=0):
        kernel = kernel or MQA_DEFAULT
        self.step(kernel, (nsplit, T, 1), (MQA_THREADS[kernel], 1, 1), [bq, bkp, bvp, bidx, bo, blse],
                  struct.pack("<5If2I", T, pos0, K, nsplit, int(dense), SM_LOG2, split_keys, split_min))

    def merge(self, bo, blse, bout, T, nsplit):
        self.step("dsa_mqa_merge", (HQ, T, 1), (256, 1, 1), [bo, blse, bout],
                  struct.pack("<2I", T, nsplit))


f32 = lambda b: b.view(np.float32)  # noqa: E731
i32 = lambda b: b.view(np.int32)    # noqa: E731


def elementwise(kernel, x, out_dtype):
    P = Plan()
    bx = P.inp(x)
    by = P.out(x.size * np.dtype(out_dtype).itemsize)
    P.step(kernel, ((x.size + 255) // 256, 1, 1), (256, 1, 1), [bx, by], struct.pack("<I", x.size))
    return P.run()[by].view(out_dtype)


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return np.abs(a - b).max() / np.abs(b).max()


# --------------------------------------------------------------------------- metal wrappers
def m_attention(q, planes, idx, pos0, nsplit=1, dense=False, K=None, kernel=None):
    T = q.shape[0]
    K = K or (idx.shape[1] if idx is not None else 1)
    idx = np.zeros((T, K), np.int32) if idx is None else idx.astype(np.int32)
    P = Plan()
    bq, bi = P.inp(q.astype(np.float32)), P.inp(idx)
    bkp, bvp = P.inp(planes[0]), P.inp(planes[1])
    if nsplit == 1:
        bo, bl = P.out(T * HQ * D * 4), P.out(T * HQ * 4)
        P.mqa(bq, bkp, bvp, bi, bo, bl, T, pos0, K, 1, dense, kernel)
        r = P.run()
        return f32(r[bo]).reshape(T, HQ, D), f32(r[bl]).reshape(T, HQ)
    bo, bl = P.scratch(T * nsplit * HQ * D * 4), P.scratch(T * nsplit * HQ * 4)
    bout = P.out(T * HQ * D * 4)
    P.mqa(bq, bkp, bvp, bi, bo, bl, T, pos0, K, nsplit, dense, kernel)
    P.merge(bo, bl, bout, T, nsplit)
    return f32(P.run()[bout]).reshape(T, HQ, D), None


def m_dsa(Pin, ln, K, cap, cache=None, pos0=0, nsplit=1, bf16=True, want_scores=False):
    """Full post-projection DSA layer on Metal for a chunk of C tokens at pos0:
    kv_append -> indexer_k_append -> scores -> topk -> sparse MQA (-> merge), one command
    buffer. cache: dict(kp, vp K/V planes [cap,264], kc [cap,128], ks [cap]) carried between
    calls."""
    C = Pin["q"].shape[0]
    if cache is None:
        cache = {"kp": np.zeros((cap, PROW), np.uint8), "vp": np.zeros((cap, PROW), np.uint8),
                 "kc": np.zeros((cap, DI), np.uint8), "ks": np.zeros(cap, np.float32)}
    P = Plan()
    bq = P.inp(Pin["q"])
    bk, bv = P.inp(Pin["kv_k"]), P.inp(Pin["kv_v"])
    bqi, bwi, bki = P.inp(Pin["qI"]), P.inp(Pin["wI"]), P.inp(Pin["kI"])
    blw, blb = P.inp(ln[0]), P.inp(ln[1])
    bkp, bvp = P.inp(cache["kp"], True), P.inp(cache["vp"], True)
    bkc, bks = P.inp(cache["kc"], True), P.inp(cache["ks"], True)
    bsc = P.out(C * cap * 4) if want_scores else P.scratch(C * cap * 4)
    bidx = P.out(C * K * 4)
    P.kv_append(bk, bv, bkp, bvp, C, pos0)
    P.ik_append(bki, blw, blb, bkc, bks, C, pos0, bf16=bf16)
    P.scores(bqi, bwi, bkc, bks, bsc, C, pos0, cap)
    P.topk(bsc, bidx, C, pos0, cap, K)
    if nsplit == 1:
        bo, bl = P.out(C * HQ * D * 4), P.scratch(C * HQ * 4)
        P.mqa(bq, bkp, bvp, bidx, bo, bl, C, pos0, K)
    else:
        bo1, bl = P.scratch(C * nsplit * HQ * D * 4), P.scratch(C * nsplit * HQ * 4)
        bo = P.out(C * HQ * D * 4)
        P.mqa(bq, bkp, bvp, bidx, bo1, bl, C, pos0, K, nsplit)
        P.merge(bo1, bl, bo, C, nsplit)
    r = P.run()
    new = {"kp": r[bkp].reshape(cap, PROW), "vp": r[bvp].reshape(cap, PROW),
           "kc": r[bkc].reshape(cap, DI), "ks": f32(r[bks])}
    out = f32(r[bo]).reshape(C, HQ, D)
    sc = f32(r[bsc]).reshape(C, cap) if want_scores else None
    return out, i32(r[bidx]).reshape(C, K), new, sc


# --------------------------------------------------------------------------- tests
def test_fp8_helpers(rng):
    codes = np.arange(256, dtype=np.uint8)
    dec = elementwise("dsa_fp8_decode", codes, np.float32)
    fin = np.isfinite(ref.fp8_e4m3_table())
    check("fp8 decode: all 254 finite codes bit-exact vs table (incl. -0, subnormals)",
          np.array_equal(dec[fin].view(np.uint32), ref._TABLE32[fin].view(np.uint32)), "exact")
    dech = elementwise("dsa_fp8_decode_h", codes, np.float32)
    check("fp8 -> fp16 (value * 2^-8) shift decode used by attention: all 254 codes exact",
          np.array_equal(dech[fin].view(np.uint32), ref._TABLE32[fin].view(np.uint32)),
          "fp16 subnormals preserved (e4m3 subnormal m*2^-9 -> fp16 m*2^-17)")

    pos = ref.fp8_e4m3_table()[:0x7F]
    mids = ((pos[:-1] + pos[1:]) / 2).astype(np.float32)
    x = np.concatenate([pos.astype(np.float32), mids, np.nextafter(mids, np.float32(0)),
                        np.nextafter(mids, np.float32(1e9)),
                        np.exp(rng.uniform(np.log(2.0 ** -14), np.log(600.0), 300000)).astype(np.float32),
                        np.float32([0.0, 448.0, 449.0, 464.0, 480.0, 1e6, 2.0 ** -10])])
    x = np.concatenate([x, -x]).astype(np.float32)
    got = elementwise("dsa_fp8_encode", x, np.uint8)
    exp = ref.fp8_e4m3_encode(x)
    orc = ref.fp8_e4m3_encode_oracle(x)
    check("fp8 encode (RNE, satfinite): Metal == numpy == nearest-even oracle",
          np.array_equal(got, exp) and np.array_equal(exp, orc),
          f"{x.size} values incl. all {2 * mids.size} exact ties, +-1 ulp, saturation; "
          f"mismatches {np.count_nonzero(got != exp)}")

    am = np.concatenate([np.exp(rng.uniform(-60, 60, 200000)),
                         448.0 * 2.0 ** np.arange(-100, 100)]).astype(np.float32)
    am = np.concatenate([am, np.nextafter(am, np.float32(0)), np.nextafter(am, np.float32(np.inf)),
                         np.float32([0.0])])
    got = elementwise("dsa_pow2_scale", am, np.float32)
    exp = ref.pow2_scale(am)
    check("pow2 scale (exact bit form) == fork formula on fp32 amax/448",
          np.array_equal(got.view(np.uint32), exp.view(np.uint32)),
          f"{am.size} amax values incl. 448*2^n and both neighbours, 0; "
          f"mismatches {np.count_nonzero(got != exp)}")


def test_kv_append(rng):
    T, cap, pos0 = 300, 400, 37
    k = (rng.standard_normal((T, D)) * np.exp(rng.uniform(-6, 6, (T, 1)))).astype(np.float32)
    v = (rng.standard_normal((T, D)) * np.exp(rng.uniform(-6, 6, (T, 1)))).astype(np.float32)
    k[0] = 0
    v[1, :128] = 0
    k[2, 5] = 448.0 * 4            # amax exactly 448*2^n
    k[3, :128] = np.float32(1e-3)
    kp0 = rng.integers(0, 256, (cap, PROW), dtype=np.uint8)
    vp0 = rng.integers(0, 256, (cap, PROW), dtype=np.uint8)
    metal_planes = {}
    for floor in (0.0, 0.5):
        P = Plan()
        bk, bv = P.inp(k), P.inp(v)
        bkp, bvp = P.inp(kp0, out=True), P.inp(vp0, out=True)
        P.kv_append(bk, bv, bkp, bvp, T, pos0, amax_floor=448.0 * floor)
        r = P.run()
        kp, vp = r[bkp].reshape(cap, PROW), r[bvp].reshape(cap, PROW)
        metal_planes[floor] = (kp[pos0:pos0 + T], vp[pos0:pos0 + T])
        ekp, evp = ref.kv_planes_encode(k, v, scale_floor=floor)
        untouched = all(np.array_equal(a[:pos0], a0[:pos0]) and np.array_equal(a[pos0 + T:], a0[pos0 + T:])
                        for a, a0 in ((kp, kp0), (vp, vp0)))
        smax = max(ref.kv_plane_scales(ekp).max(), ref.kv_plane_scales(evp).max())
        check(f"KV append -> K/V planes of 264-B fp8 rows bit-exact vs reference (scale floor {floor})",
              np.array_equal(kp[pos0:pos0 + T], ekp) and np.array_equal(vp[pos0:pos0 + T], evp) and untouched,
              f"T={T} at pos {pos0}; zero/partial-zero groups, amax=448*2^n, scales "
              f"2^{int(np.log2(smax))}..; rows outside untouched in both planes")
    kp_f0, vp_f0 = metal_planes[0.0]                     # Metal-written planes, no floor
    kd, vd = ref.kv_planes_decode(kp_f0, vp_f0)
    ok, worst = True, 0.0
    for x, xd, s in ((k, kd, ref.kv_plane_scales(kp_f0)), (v, vd, ref.kv_plane_scales(vp_f0))):
        bound = np.maximum(2.0 ** -4 * np.abs(x), 2.0 ** -10 * np.repeat(s, 128, 1))
        err = np.abs(xd.astype(np.float64) - x)
        ok &= bool(np.all(err <= bound))
        worst = max(worst, float(np.max(err / np.where(bound > 0, bound, 1))))
    relrms = np.sqrt(((kd - k) ** 2).sum() / (k ** 2).sum())
    check("fp8 KV emulation error bound vs float32: |x - deq| <= max(2^-4|x|, 2^-10 s)", ok,
          f"max err/bound {worst:.3f}; relative RMS error of K {relrms:.2e} (e4m3 RNE ~ 2^-5)")


def test_indexer_k_append(rng):
    T, cap, pos0 = 257, 300, 11
    kI = (rng.standard_normal((T, DI)) * 3 + rng.standard_normal((T, 1))).astype(np.float32)
    lw, lb = ref.synth_ln(rng)
    for norm, bf16 in ((False, False), (False, True), (True, True)):
        P = Plan()
        bk, bw, bb = P.inp(kI), P.inp(lw), P.inp(lb)
        bkc = P.inp(np.zeros((cap, DI), np.uint8), out=True)
        bks = P.inp(np.zeros(cap, np.float32), out=True)
        P.ik_append(bk, bw, bb, bkc, bks, T, pos0, bf16=bf16, norm=norm)
        r = P.run()
        kc, ks = r[bkc].reshape(cap, DI)[pos0:pos0 + T], f32(r[bks])[pos0:pos0 + T]
        ec, es = ref.indexer_k_encode(kI, lw, lb, bf16=bf16, norm=norm)
        what = f"{'LayerNorm(eps 1e-6) -> ' if norm else ''}{'bf16 -> ' if bf16 else ''}fp8, per-token pow2 scale"
        if not norm:
            check(f"indexer K append [{what}] bit-exact", np.array_equal(kc, ec) and np.array_equal(ks, es),
                  f"T={T} at pos {pos0}")
        else:
            # fp32 LayerNorm (Metal) vs fp64 (numpy): rounding may flip a code at a bf16 or
            # fp8 boundary; dequantized values must agree to one e4m3 step.
            dm = ref.dequantize_groups(kc, ks[:, None], DI)
            de = ref.dequantize_groups(ec, es[:, None], DI)
            step = 2.0 ** -3 * np.abs(de) + 2.0 ** -9 * es[:, None]
            same = np.mean(kc == ec)
            check(f"indexer K append [{what}] vs fp64 LayerNorm",
                  np.all(np.abs(dm - de) <= step + 1e-30) and same > 0.999 and np.array_equal(ks, es),
                  f"codes identical {same * 100:.3f}%, all others within 1 e4m3 step; scales identical")


def test_topk(rng):
    cases = []
    # (label, C, pos0, ld, K, scores builder)
    K = 2048
    C, pos0 = 24, 2036                     # n = 2037..2060 crosses K (k > n edge, n == K, n > K)
    ld = pos0 + C
    base = rng.standard_normal((C, ld)).astype(np.float32)
    cases.append(("random, n across K=2048 (n<K, n==K, n>K)", C, pos0, ld, K, base))
    ties = (np.round(rng.standard_normal((C, ld)) * 1.5) / 2).astype(np.float32)
    cases.append(("0.5-quantized ties (~13 distinct values)", C, pos0, ld, K, ties))
    const = np.full((C, ld), 0.25, np.float32)
    cases.append(("all scores equal", C, pos0, ld, K, const))
    z = np.where(rng.random((C, ld)) < 0.5, np.float32(0.0), np.float32(-0.0))
    z[:, ::101] = 1.0
    z[:, ::7] = -3.0
    cases.append(("+0/-0 mixes (relu zeros) + few positives", C, pos0, ld, K, z))
    C2, pos02, K2 = 6, 94, 7
    sm = (np.round(rng.standard_normal((C2, 100)) * 2)).astype(np.float32)
    cases.append(("K=7, n=95..100, integer-valued ties", C2, pos02, 100, K2, sm))
    n_big = 65536
    big = rng.standard_normal((3, n_big)).astype(np.float32)
    big[1] = np.round(big[1] * 4) / 4
    big[2, :] = rng.integers(-3, 4, n_big).astype(np.float32)
    cases.append(("n = 65534..65536 (random, 0.25-ties, 7-level ties)", 3, n_big - 3, n_big, K, big))
    negs = []
    for label, C, pos0, ld, K, sc in cases:
        P = Plan()
        bs, bi = P.inp(sc), P.out(C * K * 4)
        P.topk(bs, bi, C, pos0, ld, K)
        got = i32(P.run()[bi]).reshape(C, K)
        exp = ref.topk_rows(sc, pos0, K, "low")
        # independent check: numpy stable argsort (descending, ties -> lower index)
        ind = np.full((C, K), -1, np.int32)
        for c in range(C):
            n = pos0 + c + 1
            sel = np.arange(n) if n <= K else \
                np.sort(np.argsort(-(sc[c, :n].astype(np.float64) + 0.0), kind="stable")[:K])
            ind[c, :len(sel)] = sel
        check(f"top-k exact vs numpy argsort: {label}", np.array_equal(got, exp) and np.array_equal(got, ind),
              f"C={C}, K={K}, n={pos0 + 1}..{pos0 + C}; rows differing {int(np.any(got != ind, 1).sum())}")
        if "ties" in label or "equal" in label:
            hi_ = ref.topk_rows(sc, pos0, K, "high")
            nd = int(np.any(hi_ != got, 1).sum())
            negs.append(nd)
    check("top-k negative control: tie -> HIGHER index reading is detected on every tie case",
          len(negs) == 4 and min(negs) > 0, f"rows differing from tie='high' per tie case: {negs}")


def test_scores(rng):
    N, C = 1000, 24
    pos0 = N - C
    kI = rng.standard_normal((N, DI)).astype(np.float32)
    lw, lb = ref.synth_ln(rng)
    kc, ks = ref.indexer_k_encode(kI, lw, lb)
    qI = rng.standard_normal((C, HI, DI)).astype(np.float32)
    wI = rng.standard_normal((C, HI)).astype(np.float32)
    q8, wp = ref.indexer_q_quant(qI, wI)
    exp = ref.indexer_scores(q8, wp, kc, ks, pos0)
    for qb, sl in ((8, slice(None)), (1, slice(C - 1, C))):
        Cq = exp[sl].shape[0]
        p0 = pos0 + (sl.start or 0)
        P = Plan()
        bq, bw, bkc, bks = P.inp(qI[sl]), P.inp(wI[sl]), P.inp(kc), P.inp(ks)
        bsc = P.out(Cq * N * 4)
        P.scores(bq, bw, bkc, bks, bsc, Cq, p0, N, qb=qb)
        got = f32(P.run()[bsc]).reshape(Cq, N)
        e = exp[sl]
        fin = np.isfinite(e)
        mask_ok = np.array_equal(np.isfinite(got), fin) and np.all(got[~fin] == -np.inf)
        err = np.abs(got[fin].astype(np.float64) - e[fin]).max() / np.abs(e[fin]).max()
        check(f"indexer scores (fp8 q.k, relu, head weights, causal) QB={qb} vs exact fp64",
              mask_ok and err < REL_TOL,
              f"C={Cq} at pos {p0}, N={N}: max|d|/max|ref| {err:.2e}; -inf exactly on s > t")


def test_attention(rng):
    N, C, K = 600, 32, 160
    pos0 = N - C
    k = rng.standard_normal((N, D)).astype(np.float32)
    v = rng.standard_normal((N, D)).astype(np.float32)
    planes = ref.kv_planes_encode(k, v)
    kd, vd = ref.kv_planes_decode(*planes)
    q = (rng.standard_normal((C, HQ, D)) * 2).astype(np.float32)
    idx = np.full((C, K), -1, np.int32)
    for c in range(C):
        m = int(rng.integers(1, K + 1))
        idx[c, :m] = np.sort(rng.choice(pos0 + c + 1, m, replace=False))
    idx[0, :] = -1                                           # empty selection -> 0
    exp = ref.masked_dense_mqa(q, kd, vd, ref.idx_to_mask(idx, N))
    idx2 = idx.copy()                                        # -1 holes + out-of-range entries
    idx2[:, 3::7] = -1
    idx2[:, 5::11] = N + 5
    idx2[5, 0] = pos0 + 5 + 1                                # just beyond the causal limit
    exp2 = ref.masked_dense_mqa(q, kd, vd, ref.idx_to_mask(np.where(idx2 > pos0 + np.arange(C)[:, None], -1, idx2), N))
    full = np.full((C, N), -1, np.int32)
    for c in range(C):
        full[c, :pos0 + c + 1] = np.arange(pos0 + c + 1)
    outs = {}
    for kern in ("dsa_sparse_mqa", "dsa_sparse_mqa_mma"):
        tag = "scalar" if kern == "dsa_sparse_mqa" else "MMA"
        for ns in (1, 4, 16):
            o, _ = m_attention(q, planes, idx, pos0, nsplit=ns, kernel=kern)
            outs[(kern, ns)] = o
            check(f"[{tag}] sparse MQA (fp8 K/V gathered + decoded) == dense attention masked to "
                  f"the selected set, nsplit={ns}", rel(o, exp) < REL_TOL and np.all(o[0] == 0),
                  f"C={C}, N={N}, |sel| 1..{K}, one empty row; max|d|/max|ref| {rel(o, exp):.2e}")
        o2, _ = m_attention(q, planes, idx2, pos0, kernel=kern)
        check(f"[{tag}] sparse MQA skips -1 holes and out-of-range (> t) indices",
              rel(o2, exp2) < REL_TOL, f"max|d|/max|ref| {rel(o2, exp2):.2e}")
        for ns in (1, 16):                                   # bit-exact: all visible == dense mode
            o_sp, _ = m_attention(q, planes, full, pos0, nsplit=ns, kernel=kern)
            o_dn, _ = m_attention(q, planes, None, pos0, nsplit=ns, dense=True, K=1, kernel=kern)
            check(f"[{tag}] selection = all visible keys: sparse path == dense causal path "
                  f"bit-for-bit (nsplit={ns})", np.array_equal(o_sp.view(np.uint32), o_dn.view(np.uint32)),
                  f"and vs fp64 causal reference {rel(o_dn, ref.masked_dense_mqa(q, kd, vd, full >= 0)):.2e}")
    d = rel(outs[("dsa_sparse_mqa_mma", 1)], outs[("dsa_sparse_mqa", 1)])
    check("MMA kernel vs scalar kernel (two independent implementations)", d < REL_TOL,
          f"max|d|/max|ref| {d:.2e}")


def m_split_parts(q, planes, idx, pos0, nsplit, split_keys, split_min, kernel=None):
    """Split-K MQA (mqa round) with the partials exposed: o_part [T, nsplit, 16, 256] pre-filled
    with NaN (an empty split must never be written or read), lse_part [T, nsplit, 16], and the
    dsa_mqa_merge output [T, 16, 256], one command buffer."""
    T, K = idx.shape
    P = Plan()
    bq, bi = P.inp(q.astype(np.float32)), P.inp(idx.astype(np.int32))
    bkp, bvp = P.inp(planes[0]), P.inp(planes[1])
    bo = P.inp(np.full(T * nsplit * HQ * D, np.nan, np.float32), True)
    bl = P.inp(np.full(T * nsplit * HQ, np.nan, np.float32), True)
    bout = P.out(T * HQ * D * 4)
    P.mqa(bq, bkp, bvp, bi, bo, bl, T, pos0, K, nsplit, False, kernel, split_keys, split_min)
    P.merge(bo, bl, bout, T, nsplit)
    r = P.run()
    return (f32(r[bo]).reshape(T, nsplit, HQ, D), f32(r[bl]).reshape(T, nsplit, HQ),
            f32(r[bout]).reshape(T, HQ, D))


def host_merge(o, lse, weights="lse", drop=None):
    """fp64 log-sum-exp merge of kernel partials (skipping lse = -inf splits), or a BROKEN one
    (negative controls): weights="uniform" ignores lse; drop=s leaves out the first non-empty
    split s; weights="shifted" pairs each split's o with the next split's lse."""
    T, ns = lse.shape[:2]
    out = np.zeros((T, HQ, D))
    for t in range(T):
        for h in range(HQ):
            ls = lse[t, :, h].astype(np.float64)
            live = [s for s in range(ns) if np.isfinite(ls[s])]
            if drop is not None and len(live) > 1:
                live = live[:drop] + live[drop + 1:]
            if not live:
                continue
            M = max(ls[s] for s in live)
            if weights == "uniform":
                w = {s: 1.0 for s in live}
            elif weights == "shifted":
                w = {s: 2.0 ** (ls[live[(i + 1) % len(live)]] - M) for i, s in enumerate(live)}
            else:
                w = {s: 2.0 ** (ls[s] - M) for s in live}
            out[t, h] = sum(w[s] * o[t, s, h].astype(np.float64) for s in live) / sum(w.values())
    return out


def test_split_k(rng):
    """mqa round: split width ch = n <= split_min ? n : max(ceil(n / nsplit), split_keys), per
    query, never from T / pos0; empty splits write only lse = -inf; exact merge identity."""
    N, C, K = 1200, 8, 1000
    pos0 = N - C
    k = rng.standard_normal((N, D)).astype(np.float32)
    v = rng.standard_normal((N, D)).astype(np.float32)
    planes = ref.kv_planes_encode(k, v)
    kd, vd = ref.kv_planes_decode(*planes)
    q = (rng.standard_normal((C, HQ, D)) * 2).astype(np.float32)
    idx = np.full((C, K), -1, np.int32)
    for c in range(C):                                       # K of the pos0+c+1 visible keys, ascending;
        m = K - 2 + c if c < 2 else K                        # rows 0, 1: K-2, K-1 entries then -1 padding
        idx[c, :m] = np.sort(rng.choice(pos0 + c + 1, m, replace=False))
    exp = ref.masked_dense_mqa(q, kd, vd, ref.idx_to_mask(idx, N))
    for kern in ("dsa_sparse_mqa", "dsa_sparse_mqa_mma"):
        tag = "scalar" if kern == "dsa_sparse_mqa" else "MMA"
        o1, _ = m_attention(q, planes, idx, pos0, nsplit=1, kernel=kern)
        for ns, sk in ((16, 64), (16, 128), (8, 128), (64, 16), (3, 0)):
            o, lse, out = m_split_parts(q, planes, idx, pos0, ns, sk, 0, kern)
            hm = host_merge(o, lse)
            empty = ~np.isfinite(lse)
            nan_unread = np.all(np.isfinite(out)) and np.isnan(o[np.broadcast_to(empty[..., None], o.shape)]).all()
            check(f"[{tag}] split-K (nsplit={ns}, split_keys={sk}) + dsa_mqa_merge == masked dense reference",
                  rel(out, exp) < REL_TOL and rel(out, hm) < REL_TOL and nan_unread,
                  f"vs fp64 {rel(out, exp):.2e}, vs host fp64 merge of the kernel partials {rel(out, hm):.2e}; "
                  f"{int(empty.sum())} empty (split, head) partials: lse=-inf, o_part never written (NaN) and never read")
        # identity: split_min >= every key count -> bitwise the nsplit=1 kernel (merge path)
        _, _, oid = m_split_parts(q, planes, idx, pos0, 16, 64, K, kern)
        check(f"[{tag}] split_min >= key count: split launch + merge == nsplit=1 kernel bit-for-bit",
              np.array_equal(oid.view(np.uint32), o1.view(np.uint32)), f"T={C}, nsplit=16")
    # negative controls on the merge: each broken variant must miss the reference by far
    o, lse, out = m_split_parts(q, planes, idx, pos0, 16, 64, 0)
    for name, kw in (("lse ignored (uniform weights)", {"weights": "uniform"}),
                     ("one split dropped", {"drop": 3}),
                     ("lse paired with the wrong split", {"weights": "shifted"})):
        bad = host_merge(o, lse, **kw)
        check(f"merge negative control: {name} fails loudly", rel(bad, exp) > 100 * REL_TOL,
              f"max|d|/max|ref| {rel(bad, exp):.2e} (correct merge {rel(out, exp):.2e})")


def test_pipeline(rng):
    T, K = 320, 64
    Pn = ref.synth_inputs(rng, T)
    ln = ref.synth_ln(rng)
    out, idx, cache, sc = m_dsa(Pn, ln, K, T, want_scores=True)
    # selection: exact vs numpy top-k on the Metal scores; vs the fp64 pipeline up to near-ties
    check("pipeline top-k == numpy top-k of the Metal scores (exact)",
          np.array_equal(idx, ref.topk_rows(sc, 0, K)), f"T={T}, K={K}")
    out_r, cache_r, idx_r, sc_r = ref.dsa_core(**Pn, ln_w=ln[0], ln_b=ln[1], k=K)
    rows_ok = np.array_equal(cache["kp"], cache_r["kp"]) and np.array_equal(cache["vp"], cache_r["vp"])
    diff_rows = np.any(idx != idx_r, 1)
    near = True
    for c in np.nonzero(diff_rows)[0]:           # every disagreement must be a near-tie at the k-th
        a, b = set(idx[c]) - set(idx_r[c]), set(idx_r[c]) - set(idx[c])
        kth = np.sort(sc_r[c, :c + 1])[::-1][K - 1]
        near &= all(abs(sc_r[c, j] - kth) <= 1e-5 * np.abs(sc_r[c, :c + 1]).max() for j in a | b)
    check("pipeline selection vs fp64-score reference: identical except near-ties",
          rows_ok and near, f"K/V plane rows bit-exact; rows with a differing set {int(diff_rows.sum())}/{T}, "
          "all swaps within 1e-5 of the k-th score")
    kd, vd = ref.kv_planes_decode(cache["kp"], cache["vp"])
    exp = ref.sparse_mqa(Pn["q"], kd, vd, idx, 0)
    check("pipeline T=320 K=64 (append -> indexer -> top-k -> sparse MQA) vs reference",
          rel(out, exp) < REL_TOL, f"max|d|/max|ref| {rel(out, exp):.2e} (attention on Metal's selection)")

    od_neg, _ = m_attention(Pn["q"], (cache["kp"], cache["vp"]), None, 0, dense=True, K=1)
    check("pipeline negative control: selection matters (sparse K=64 vs dense causal differ)",
          rel(od_neg[K:], out[K:]) > 100 * REL_TOL and np.array_equal(od_neg[:K].view(np.uint32), out[:K].view(np.uint32)),
          f"rows t >= K differ by {rel(od_neg[K:], out[K:]):.2e}; rows t < K (all keys selected) bitwise equal")

    # chunked prefill + decode == one-shot, bit-for-bit (state lives in the device caches)
    outs, c = [], None
    for a, b in ((0, 200), (200, 201), (201, 202), (202, 203), (203, 204), (204, 320)):
        o, _, c, _ = m_dsa({kk: vv[a:b] for kk, vv in Pn.items()}, ln, K, T, cache=c, pos0=a)
        outs.append(o)
    check("pipeline prefill(200) + 4x decode(1) + chunk(116) == one-shot (bitwise)",
          np.array_equal(np.concatenate(outs).view(np.uint32), out.view(np.uint32)), "exact")
    o16, _, _, _ = m_dsa(Pn, ln, K, T, nsplit=8)
    check("pipeline split-K decode path (nsplit=8 + merge) vs nsplit=1", rel(o16, out) < REL_TOL,
          f"max|d|/max|ref| {rel(o16, out):.2e}")

    # causality: every input at t > t0 replaced -> out[<= t0] bitwise unchanged
    t0 = 150
    P2 = {kk: vv.copy() for kk, vv in Pn.items()}
    for kk in P2:
        P2[kk][t0 + 1:] = (rng.standard_normal(P2[kk][t0 + 1:].shape) * 4).astype(np.float32)
    o2, _, _, _ = m_dsa(P2, ln, K, T)
    check("pipeline causality: out[<=t0] bitwise unchanged when all inputs[>t0] change",
          np.array_equal(o2[:t0 + 1].view(np.uint32), out[:t0 + 1].view(np.uint32)) and
          not np.array_equal(o2[t0 + 1:], out[t0 + 1:]), f"t0={t0}, T={T}, K={K}")

    # topk >= T: DSA == dense causal attention, bitwise vs the dense kernel
    o3, idx3, c3, _ = m_dsa(Pn, ln, 2048, T)
    od, _ = m_attention(Pn["q"], (c3["kp"], c3["vp"]), None, 0, dense=True, K=1)
    causal = np.tril(np.ones((T, T), bool))
    check("topk=2048 >= T=320: DSA layer == dense causal MQA (bitwise), idx == [0..t]",
          np.array_equal(o3.view(np.uint32), od.view(np.uint32)) and
          np.array_equal(idx3[:, :T], np.where(causal, np.arange(T), -1)) and np.all(idx3[:, T:] == -1),
          f"and vs fp64 full causal attention {rel(o3, ref.masked_dense_mqa(Pn['q'], kd, vd, causal)):.2e}")

    # fp8 effect vs a float32 (unquantized) reference: informative, loose bound
    kf, vf = Pn["kv_k"], Pn["kv_v"]
    of32 = ref.sparse_mqa(Pn["q"], kf, vf, idx, 0)
    q8f = ref.indexer_scores(*ref.indexer_q_quant(Pn["qI"], Pn["wI"]), cache["kc"], cache["ks"], 0)
    kn = ref.layer_norm(Pn["kI"], *ln)
    s32 = np.einsum("chd,nd->chn", Pn["qI"].astype(np.float64), kn)
    s32 = (np.maximum(s32, 0) * Pn["wI"][..., None]).sum(1) * ref.WEIGHTS_SCALE
    s32 = np.where(causal, s32, -np.inf)
    idx32 = ref.topk_rows(s32, 0, K)
    recall = np.mean([len(set(idx[c]) & set(idx32[c])) / min(K, c + 1) for c in range(T)])
    e_out = rel(of32, exp)
    check("fp8 vs float32 reference (KV + indexer): attention rel err and top-k recall",
          e_out < 0.1 and recall > 0.8 and np.isfinite(q8f[causal]).all(),
          f"attention max|d|/max|ref| {e_out:.2e} (same selection, fp8 vs fp32 K/V); "
          f"top-k recall of fp8 indexer vs fp32 indexer {recall * 100:.1f}%")


# --------------------------------------------------------------------------- timing
def synth_cache(rng, N):
    """Random valid fp8 codes (no NaN codes) + pow2 scales; avoids materializing fp32 K/V.
    Returns ((kplane, vplane) [N,264] each, indexer codes, indexer scales)."""
    planes = []
    for _ in range(2):
        pl = rng.integers(0, 0x7F, (N, PROW), dtype=np.uint8) | (rng.integers(0, 2, (N, PROW), dtype=np.uint8) << 7)
        pl[:, D:] = (2.0 ** rng.integers(-10, -6, (N, 2))).astype(np.float32).view(np.uint8)
        planes.append(pl)
    kc = rng.integers(0, 0x7F, (N, DI), dtype=np.uint8) | (rng.integers(0, 2, (N, DI), dtype=np.uint8) << 7)
    ks = (2.0 ** rng.integers(-10, -6, N)).astype(np.float32)
    return tuple(planes), kc, ks


def bench(rng, Ts):
    ln = ref.synth_ln(rng)
    for N in Ts:
        (kpl, vpl), kc, ks = synth_cache(rng, N)
        for C, label in ((1, "decode"), (64, "prefill64")):
            pos0 = N - C
            Pn = ref.synth_inputs(rng, C)
            nsplit = 32 if C == 1 else 4          # best of the sweep in REPORT-dsa.md
            P = Plan()
            bq = P.inp(Pn["q"])
            bk, bv, bqi, bwi, bki = (P.inp(Pn[x]) for x in ("kv_k", "kv_v", "qI", "wI", "kI"))
            blw, blb = P.inp(ln[0]), P.inp(ln[1])
            bkp, bvp, bkc, bks = P.inp(kpl), P.inp(vpl), P.inp(kc), P.inp(ks)
            bsc, bidx = P.scratch(C * N * 4), P.scratch(C * ref.TOPK * 4)
            P.kv_append(bk, bv, bkp, bvp, C, pos0)
            P.ik_append(bki, blw, blb, bkc, bks, C, pos0)
            P.scores(bqi, bwi, bkc, bks, bsc, C, pos0, N)
            P.topk(bsc, bidx, C, pos0, N, ref.TOPK)
            if nsplit == 1:
                bo, bl = P.out(C * HQ * D * 4), P.scratch(C * HQ * 4)
                P.mqa(bq, bkp, bvp, bidx, bo, bl, C, pos0, ref.TOPK)
            else:
                bo1, bl = P.scratch(C * nsplit * HQ * D * 4), P.scratch(C * nsplit * HQ * 4)
                bo = P.out(C * HQ * D * 4)
                P.mqa(bq, bkp, bvp, bidx, bo1, bl, C, pos0, ref.TOPK, nsplit)
                P.merge(bo1, bl, bo, C, nsplit)
            r = P.run(iters=30 if N > 8192 else 50,
                      label=f"DSA layer {label} T={N} (C={C} at pos {pos0}, nsplit={nsplit})")
            check(f"timing run DSA layer {label} T={N}: output finite", np.isfinite(f32(r[bo])).all(),
                  f"{C} x 16 x 256")
        # attention kernels alone, scalar vs MMA, on a random 2048-of-N selection
        for C, ns in ((1, 32), (64, 4)):
            q = rng.standard_normal((C, HQ, D)).astype(np.float32)
            idx = np.stack([np.sort(rng.choice(N - C + c + 1, ref.TOPK, replace=False))
                            for c in range(C)]).astype(np.int32)
            for kern in ("dsa_sparse_mqa", "dsa_sparse_mqa_mma"):
                P = Plan()
                bq, bkp, bvp, bi = P.inp(q), P.inp(kpl), P.inp(vpl), P.inp(idx)
                bo1, bl = P.scratch(C * ns * HQ * D * 4), P.scratch(C * ns * HQ * 4)
                bo = P.out(C * HQ * D * 4)
                P.mqa(bq, bkp, bvp, bi, bo1, bl, C, N - C, ref.TOPK, ns, kernel=kern)
                P.merge(bo1, bl, bo, C, ns)
                P.run(iters=30, label=f"attention only {kern} C={C} T={N} nsplit={ns}")
        # dense causal decode over all N keys (reference cost of attending without selection)
        Pn = ref.synth_inputs(rng, 1)
        for ns in (32, 128):
            P = Plan()
            bq, bkp, bvp = P.inp(Pn["q"]), P.inp(kpl), P.inp(vpl)
            bi = P.inp(np.zeros(1, np.int32))
            bo1, bl = P.scratch(ns * HQ * D * 4), P.scratch(ns * HQ * 4)
            bo = P.out(HQ * D * 4)
            P.mqa(bq, bkp, bvp, bi, bo1, bl, 1, N - 1, 1, ns, dense=True)
            P.merge(bo1, bl, bo, 1, ns)
            P.run(iters=30, label=f"dense MQA decode over all T={N} keys, nsplit={ns}")
        del kpl, vpl, kc, ks


def main():
    global LIB
    fast = "--fast" in sys.argv
    print("== reference property selftests (numpy) ==")
    for r in ref.selftest(verbose=True):
        results.append(("ref: " + r[0], r[1], r[2]))
    LIB = build()
    print("\n== Metal vs reference ==")
    rng = np.random.default_rng(20261217)
    test_fp8_helpers(rng)
    test_kv_append(rng)
    test_indexer_k_append(rng)
    test_topk(rng)
    test_scores(rng)
    test_attention(rng)
    test_split_k(rng)
    test_pipeline(rng)

    bench(rng, (4096,) if fast else (4096, 65536))
    print("\nTimings (GPU time from MTLCommandBuffer GPUStart/EndTime; synthetic data, cache-warm).\n"
          "  plan    = all steps in one command buffer with barriers (median / min of single runs)\n"
          "  batched = the same thing repeated back-to-back in one command buffer, per repetition\n"
          "  per-step rows: that kernel alone, single-run median and batched")
    for label, t in timings:
        print(f"  {label}: plan median {t['plan_median_us']:.1f} us, min {t['plan_min_us']:.1f}, "
              f"batched {t['plan_batched_us']:.1f} us")
        if len(t["steps"]) > 1:
            for s in t["steps"]:
                print(f"      {s['kernel']:<24} median {s['median_us']:8.1f} us   batched {s['batched_us']:8.1f} us")
    if timings:
        print(f"  device: {timings[0][1]['device']}, compile: {timings[0][1]['compile']}")

    nfail = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - nfail}/{len(results)} checks passed")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
