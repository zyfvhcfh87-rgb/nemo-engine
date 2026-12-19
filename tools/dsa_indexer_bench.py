"""DSA indexer microbench: scores + top-k kernels alone, GPU time (synthetic data only).

SYNTHETIC tensors only (random fp8 indexer codes / pow2 scales, numpy queries); never opens
weights/**. Uses the plan-driven harness of kernels/dsa (tests/test_dsa.py Plan). Largest
buffer: scores [64, 131072] fp32 = 33.5 MB.

usage: .venv/bin/python tools/dsa_indexer_bench.py [--keys 4096,32768,131072] [--rows 1,64]
                                                     [--iters 30] [--variants base,...] [--json]
Variants (kernel routes the backend can take; see REPORT-perf-dsa-indexer.md):
  base     dsa_indexer_scores_q{1,8} + dsa_topk                      (pre-round path)
  mma      dsa_indexer_scores_mma (simdgroup matrices, bitwise base) + dsa_topk
  mt       base scores + multi-threadgroup top-k (dsa_topk_mt_*; exact)
  mma+mt   both
  auto     the backend's default routing: mma for >= 16 rows (BackendOptions::kDsaScoresMmaMinN),
           mt for <= 16 rows whose keys >= 16384 (dsa_topk_mt_min), base otherwise
  mt@S     multi-threadgroup top-k with a fixed segment length S (tuning)
  mma@K    simdgroup-matrix scores with K keys per threadgroup (tuning)
Every variant's selection is checked equal to base's (idx hash) -- the routes are exact.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import test_dsa as T  # noqa: E402

ref = T.ref


def arg(name, default):
    if name in sys.argv:
        return sys.argv[sys.argv.index(name) + 1]
    return default


def main():
    keys = [int(x) for x in arg("--keys", "4096,32768,131072").split(",")]
    rows = [int(x) for x in arg("--rows", "1,64").split(",")]
    iters = int(arg("--iters", "30"))
    variants = arg("--variants", "base").split(",")
    T.LIB = T.SRC
    T.build()
    T.LIB = T.SRC
    rng = np.random.default_rng(20261219)
    out = []
    base_hash = {}
    for N in keys:
        kc = rng.integers(0, 0x7F, (N, ref.DI), dtype=np.uint8) | (rng.integers(0, 2, (N, ref.DI), dtype=np.uint8) << 7)
        ks = (2.0 ** rng.integers(-10, -6, N)).astype(np.float32)
        for C in rows:
            pos0 = N - C
            Pn = ref.synth_inputs(rng, C)
            ld = (N + 3) & ~3
            for v in variants:
                P = T.Plan()
                bqi, bwi, bkc, bks = P.inp(Pn["qI"]), P.inp(Pn["wI"]), P.inp(kc), P.inp(ks)
                bsc, bidx = P.scratch(C * ld * 4), P.out(C * ref.TOPK * 4)
                if v == "auto":   # == MetalBackend::dsa_indexer_topk defaults (one pass: scores <= 64 MiB)
                    parts = (["mma"] if C >= 16 else []) + (["mt"] if C <= 16 and N >= 16384 and N > ref.TOPK else [])
                else:
                    parts = v.split("+")
                mt = next((x for x in parts if x.startswith("mt")), None)
                mma = next((x for x in parts if x.startswith("mma")), None)
                if mma:
                    P.scores_mma(bqi, bwi, bkc, bks, bsc, C, pos0, ld, kpt=int(mma[4:]) if "@" in mma else None)
                else:
                    P.scores(bqi, bwi, bkc, bks, bsc, C, pos0, ld)
                if mt:
                    P.topk_mt(bsc, bidx, C, pos0, ld, ref.TOPK, int(mt[3:]) if "@" in mt else None)
                else:
                    P.topk(bsc, bidx, C, pos0, ld, ref.TOPK)
                r = P.run(iters=iters, label=f"{v} N={N} C={C}")
                t = T.timings[-1][1]
                idx = r[bidx].view(np.int32).reshape(C, ref.TOPK)
                rec = {"variant": v, "keys": N, "rows": C, "plan_batched_us": t["plan_batched_us"],
                       "plan_median_us": t["plan_median_us"],
                       "steps": [(s["kernel"], s["batched_us"], s["median_us"]) for s in t["steps"]],
                       "idx_hash": hashlib.sha1(idx.tobytes()).hexdigest()[:16]}
                rec["same_as_base"] = rec["idx_hash"] == base_hash.setdefault((N, C), rec["idx_hash"])
                out.append(rec)
                st = "  ".join(f"{k} {b:.1f}" for k, b, _ in rec["steps"])
                print(f"N={N:>6} C={C:>2} {v:<8} plan batched {rec['plan_batched_us']:8.1f} us  "
                      f"(median {rec['plan_median_us']:8.1f})  | {st}  | idx == first variant: {rec['same_as_base']}", flush=True)
    if "--json" in sys.argv:
        print(json.dumps(out))


if __name__ == "__main__":
    main()
