#!/usr/bin/env python3
"""Sum kernel-event GPU time per op (and per dense shape) of one nemo event log.

usage: kev_sum.py EVENTS.jsonl [--phase prefill] [--shapes]

Reads the `kernel` events (src/diag/tracer.cpp TimedBackend::emit; needs --log-level debug
--kernel-events on), keeps one phase (default prefill), and prints per op name: calls, total ms,
mean us; with --shapes also per matmul (name, rows, cols, n).
"""
import json
import sys
from collections import defaultdict


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return 2
    path = args[0]
    phase = "prefill"
    if "--phase" in args:
        phase = args[args.index("--phase") + 1]
    shapes = "--shapes" in args
    by = defaultdict(lambda: [0, 0.0])
    by_shape = defaultdict(lambda: [0, 0.0])
    phases = defaultdict(int)
    with open(path) as f:
        for line in f:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("ev") != "kernel":
                continue
            phases[e.get("phase")] += 1
            if phase != "all" and e.get("phase") != phase:
                continue
            us = float(e.get("us", 0))
            name = e.get("name", "?")
            by[name][0] += 1
            by[name][1] += us
            if shapes and name.startswith("matmul"):
                k = (name, e.get("r"), e.get("c"), e.get("n"))
                by_shape[k][0] += 1
                by_shape[k][1] += us
    print("phases seen:", dict(phases))
    tot = sum(v[1] for v in by.values())
    dense = sum(v[1] for k, v in by.items() if k.startswith("matmul"))
    print(f"phase {phase}: total {tot / 1e3:.1f} ms, dense matmul {dense / 1e3:.1f} ms")
    for k, (c, us) in sorted(by.items(), key=lambda kv: -kv[1][1]):
        print(f"  {k:24s} calls {c:6d}  {us / 1e3:9.2f} ms  mean {us / max(c, 1):9.1f} us")
    if shapes:
        print("dense shapes:")
        for k, (c, us) in sorted(by_shape.items(), key=lambda kv: -kv[1][1]):
            print(f"  {k[0]:12s} {k[1]:>6}x{k[2]:<6} n={k[3]:<4} calls {c:5d}  {us / 1e3:8.2f} ms  mean {us / max(c, 1):8.1f} us")
    return 0


if __name__ == "__main__":
    sys.exit(main())
