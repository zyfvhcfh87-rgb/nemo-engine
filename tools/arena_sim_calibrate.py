#!/usr/bin/env python3
"""Fit tools/arena_policy_sim's synthetic routing knobs to the parent's REAL-weight LRU bench curve.

Targets (SYNTHESIS.md §2, real 8K-token text prompt, cold arena, chunk 64, LRU + demote, 22..32 GiB):
misses and prefetch reads at 7067 / 8352 / 10280 slots. Random search over the generator knobs;
prints the best few parameter sets as sim CLI args. Synthetic only: runs the simulator binary.

usage: tools/arena_sim_calibrate.py SIM_BINARY [N_SAMPLES] [SEED]
"""
import math
import random
import re
import subprocess
import sys

# slots: (misses, prefetch_issued) from the real bench (22, 26, 32 GiB)
TARGET = {7067: (47410, 128627), 8352: (28538, 75501), 10280: (11126, 30220)}
UNION = 163.0  # live mean prefill expert union per chunk-layer (prefill/REPORT.md)

ROW = re.compile(r"^\| (\d+) \| lru \| total \| (\d+) \| (\d+) \| ([\d.]+) \| (\d+) \| (\d+) \|")
UNI = re.compile(r"mean union ([\d.]+)")


def run(sim, knobs):
    args = [sim, "--synth", "prefill", "--slots", ",".join(map(str, TARGET)), "--policies", "lru"]
    for k, v in knobs.items():
        args += ["--" + k, str(v)]
    out = subprocess.run(args, check=True, capture_output=True, text=True).stdout
    rows = {}
    for line in out.splitlines():
        m = ROW.match(line)
        if m:
            rows[int(m.group(1))] = (int(m.group(2)), int(m.group(6)))
    u = float(UNI.search(out).group(1))
    return rows, u


def loss(rows, u):
    err = 0.0
    for s, (m, p) in TARGET.items():
        rm, rp = rows[s]
        err += math.log((rm + 1) / m) ** 2 + 0.5 * math.log((rp + 1) / p) ** 2
    return err + 0.5 * math.log(u / UNION) ** 2


def main():
    sim = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    rnd = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 7)
    space = {
        "alpha": (0.4, 1.4),
        "topic-alpha": (0.9, 2.0),
        "topic-share": (0.7, 0.99),
        "switch": (0.0005, 0.02),
        "revisit": (0.3, 0.95),
        "topics": (6, 48),
        "recall": (0.6, 0.95),
        "pool": (300, 512),
        "tail": (0.0, 0.05),
    }
    best = []
    for i in range(n):
        k = {}
        for name, (lo, hi) in space.items():
            if name in ("topics", "pool"):
                k[name] = rnd.randint(lo, hi)
            elif name == "switch":
                k[name] = round(math.exp(rnd.uniform(math.log(lo), math.log(hi))), 5)
            else:
                k[name] = round(rnd.uniform(lo, hi), 3)
        rows, u = run(sim, k)
        l = loss(rows, u)
        best.append((l, k, rows, u))
        best.sort(key=lambda t: t[0])
        best = best[:5]
        if i % 20 == 0:
            print(f"# {i}/{n} best loss {best[0][0]:.4f}", file=sys.stderr)
    for l, k, rows, u in best:
        print(f"loss {l:.4f} union {u:.1f} " + " ".join(f"--{a} {b}" for a, b in k.items()))
        for s in TARGET:
            print(f"   {s}: misses {rows[s][0]} (real {TARGET[s][0]}), pf {rows[s][1]} (real {TARGET[s][1]})")


if __name__ == "__main__":
    main()
