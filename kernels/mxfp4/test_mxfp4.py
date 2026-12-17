"""Compare the Metal MXFP4 matvec kernel against the numpy reference.

SYNTHETIC DATA ONLY: every tensor here is generated with numpy (a few MB at most).
No checkpoint / weights file is ever opened.

Steps:
  1. build the Objective-C++ harness (make), and try to offline-compile the
     .metal with `xcrun -sdk macosx metal` (needs the Metal Toolchain). If the
     toolchain is missing, the harness compiles the same source at runtime via
     MTLDevice.newLibraryWithSource (identical kernel code, same compiler front end).
  2. exact-match test on the hand-computed 32-element block (mxfp4_ref.hand_case)
  3. random packs at the real expert shapes [4096,768] (w1) and [768,4096] (w2),
     fp32 and bf16 activations: max rel err < 2e-2 vs fp32-accumulate reference
  4. edge shape (N not a multiple of rows-per-threadgroup) and the alternative
     split-half nibble order
  5. kernel timing on the synthetic data

Run:  make test      (or: ../../.venv/bin/python test_mxfp4.py)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mxfp4_ref as ref  # noqa: E402

BUILD = os.path.join(HERE, "build")
HARNESS = os.path.join(BUILD, "mxfp4_harness")
SRC = os.path.join(HERE, "mxfp4_kernels.metal")
METALLIB = os.path.join(BUILD, "mxfp4_kernels.metallib")
REL_TOL = 2e-2

results = []  # (name, ok, detail)
timings = []


def build():
    subprocess.run(["make", "-C", HERE, "all"], check=True, capture_output=True, text=True)
    r = subprocess.run(["make", "-C", HERE, "metallib"], capture_output=True, text=True)
    if r.returncode == 0 and os.path.exists(METALLIB):
        print("offline compile (xcrun -sdk macosx metal): OK ->", os.path.relpath(METALLIB, HERE))
        return True
    errs = [l for l in r.stderr.splitlines() if "error:" in l and "make:" not in l]
    msg = (errs or r.stderr.strip().splitlines() or ["?"])[0].strip()
    print("offline compile (xcrun -sdk macosx metal): UNAVAILABLE ->", msg)
    print("  falling back to runtime compile of", os.path.basename(SRC), "(newLibraryWithSource)")
    return False


def run_kernel(tag, packed, scales, x, kernel, lib, defines=(), iters=200, rows_per_tg=4):
    n, kh = packed.shape
    k = kh * 2
    d = os.path.join(BUILD, "io")
    os.makedirs(d, exist_ok=True)
    paths = {s: os.path.join(d, f"{tag}.{s}.bin") for s in ("w", "s", "x", "y")}
    np.ascontiguousarray(packed, np.uint8).tofile(paths["w"])
    np.ascontiguousarray(scales, np.uint8).tofile(paths["s"])
    np.ascontiguousarray(x).tofile(paths["x"])
    cmd = [HARNESS, lib, kernel, str(n), str(k), paths["w"], paths["s"], paths["x"], paths["y"],
           "--iters", str(iters), "--rows-per-tg", str(rows_per_tg)]
    for dfn in defines:
        cmd += ["-D", dfn]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"harness failed ({tag}): {r.stderr.strip()}")
    info = json.loads(r.stdout.strip().splitlines()[-1])
    y = np.fromfile(paths["y"], dtype=np.float32)
    assert y.shape == (n,)
    return y, info


def make_x(k, kind, rng):
    xf = rng.standard_normal(k).astype(np.float32)
    if kind == "f32":
        return xf, xf, "mxfp4_matvec_f32"
    bits = ref.f32_to_bf16_bits(xf)
    return bits, ref.bf16_bits_to_f32(bits), "mxfp4_matvec_bf16"


def rel_errs(y, yref):
    err = np.abs(y.astype(np.float64) - yref.astype(np.float64))
    scale = np.abs(yref).max()
    norm = err.max() / scale                                   # max|dy| / max|y|
    elem = (err / np.maximum(np.abs(yref), 1e-3 * scale)).max()  # elementwise, floored
    return norm, elem


def check(name, ok, detail):
    results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def test_hand_block(lib):
    packed, scales, x, yexp = ref.hand_case()
    for kind in ("f32", "bf16"):
        xin = x if kind == "f32" else ref.f32_to_bf16_bits(x)  # 0..31 exact in bf16
        kern = "mxfp4_matvec_f32" if kind == "f32" else "mxfp4_matvec_bf16"
        y, _ = run_kernel(f"hand_{kind}", packed, scales, xin, kern, lib, iters=1)
        yr = ref.matvec_ref(x, packed, scales)
        ok = (np.array_equal(y[:3], yexp[:3]) and np.array_equal(yr[:3], yexp[:3])
              and np.isnan(y[3]) and np.isnan(yr[3]))
        check(f"hand 32-elem block exact ({kind} x)", ok,
              f"metal={y.tolist()} ref={yr.tolist()} hand={yexp.tolist()}")


def test_hand_block_split_half():
    # same logical codes, packed in llama.cpp split-half order, kernel built with
    # -DMXFP4_SPLIT_HALF=1 (runtime source only) -> same hand-computed answer.
    packed, scales, x, yexp = ref.hand_case()
    codes = ref.unpack_nibbles(packed, ref.ORDER_INTERLEAVED)
    p2 = ref.pack_nibbles(codes, ref.ORDER_SPLIT_HALF)
    y, _ = run_kernel("hand_split", p2, scales, x, "mxfp4_matvec_f32", SRC,
                      defines=["MXFP4_SPLIT_HALF=1"], iters=1)
    ok = np.array_equal(y[:3], yexp[:3]) and np.isnan(y[3])
    check("hand 32-elem block exact (split-half order)", ok, f"metal={y.tolist()}")


def test_random(lib, n, k, kind, seed, rows_per_tg=4, order=ref.ORDER_INTERLEAVED,
                defines=(), time_it=True):
    rng = np.random.default_rng(seed)
    packed, scales, _ = ref.random_mxfp4(n, k, rng, order=order)
    xin, xval, kern = make_x(k, kind, rng)
    y, info = run_kernel(f"rand_{n}x{k}_{kind}_{order}", packed, scales, xin, kern, lib,
                         defines=defines, iters=200 if time_it else 1, rows_per_tg=rows_per_tg)
    y32 = ref.matvec_ref(xval, packed, scales, order=order, acc="f32")
    y64 = ref.matvec_ref(xval, packed, scales, order=order, acc="f64")
    n32, e32 = rel_errs(y, y32)
    n64, _ = rel_errs(y, y64)
    ok = np.isfinite(y).all() and n32 < REL_TOL and e32 < REL_TOL
    check(f"random W[{n},{k}] {kind} x, {order}, rows/tg={rows_per_tg}", ok,
          f"rel_err vs fp32-acc: max|dy|/max|y|={n32:.2e} elementwise={e32:.2e}; "
          f"vs fp64: {n64:.2e}")
    if time_it:
        timings.append(info)


def test_negative_control(lib):
    # The comparison must be able to fail: feed split-half-packed data to the
    # default (interleaved) kernel and require a large mismatch.
    rng = np.random.default_rng(99)
    packed, scales, _ = ref.random_mxfp4(256, 768, rng, order=ref.ORDER_SPLIT_HALF)
    x = rng.standard_normal(768).astype(np.float32)
    y, _ = run_kernel("negctl", packed, scales, x, "mxfp4_matvec_f32", lib, iters=1)
    yr = ref.matvec_ref(x, packed, scales, order=ref.ORDER_SPLIT_HALF, acc="f32")
    norm, _ = rel_errs(y, yr)
    check("negative control (wrong nibble order is detected)", norm > REL_TOL,
          f"max|dy|/max|y|={norm:.2e} (must exceed {REL_TOL})")


def main():
    have_metallib = build()
    lib = METALLIB if have_metallib else SRC

    test_hand_block(lib)
    test_hand_block_split_half()
    test_negative_control(lib)
    for (n, k) in ((4096, 768), (768, 4096)):
        for kind in ("f32", "bf16"):
            test_random(lib, n, k, kind, seed=n * 7 + k + (kind == "bf16"))
    test_random(lib, 37, 96, "f32", seed=1, rows_per_tg=4, time_it=False)
    test_random(lib, 37, 96, "f32", seed=2, rows_per_tg=1, time_it=False)
    test_random(SRC, 768, 4096, "f32", seed=3, order=ref.ORDER_SPLIT_HALF,
                defines=["MXFP4_SPLIT_HALF=1"], time_it=False)
    # rows-per-threadgroup sweep at the w1 shape (timing only matters here)
    for s in (1, 2, 8):
        test_random(lib, 4096, 768, "f32", seed=10 + s, rows_per_tg=s)

    print("\nTimings (GPU time from MTLCommandBuffer GPUStart/EndTime; synthetic data, "
          "weights fit in SLC so this is cache-warm):")
    print(f"  {'kernel':<18} {'N':>5} {'K':>5} {'rows/tg':>7} {'cb median us':>13} "
          f"{'cb min us':>10} {'batched avg us':>15} {'batched GB/s':>13}")
    for t in timings:
        print(f"  {t['kernel']:<18} {t['N']:>5} {t['K']:>5} {t['rows_per_tg']:>7} "
              f"{t['cb_median_us']:>13.2f} {t['cb_min_us']:>10.2f} {t['batched_avg_us']:>15.2f} "
              f"{t['batched_GBps']:>13.1f}")
    if timings:
        print(f"  device: {timings[0]['device']}, compile: {timings[0]['compile']}")

    nfail = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - nfail}/{len(results)} checks passed")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
