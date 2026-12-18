#!/usr/bin/env python3
"""Compare two `nemo bench --logits-dump` files (dense-quant round, REPORT-dense-quant.md).

Each file: b"NEMOLG1\\0" + int32 V, then per readout V float32 logits + int32 token taken
next. Reports the free-running token streams (identical prefix length, first divergence and
the reference's top-2 margin there) and, over the common prefix, per-readout logits rel-L2
and argmax agreement. Usage: tools/logits_cmp.py REF.lg OTHER.lg
"""
import array
import math
import struct
import sys


def load(path):
    with open(path, "rb") as f:
        if f.read(8) != b"NEMOLG1\0":
            sys.exit(f"{path}: not a logits dump")
        (v,) = struct.unpack("<i", f.read(4))
        recs = []
        while True:
            lg = array.array("f")
            try:
                lg.fromfile(f, v)
            except EOFError:
                break
            t = f.read(4)
            if len(t) < 4:
                break
            recs.append((lg, struct.unpack("<i", t)[0]))
    return recs


def argmax(x):
    return max(range(len(x)), key=x.__getitem__)


def main():
    a = load(sys.argv[1])
    b = load(sys.argv[2])
    n = min(len(a), len(b))
    same = 0
    while same < n and a[same][1] == b[same][1]:
        same += 1
    print(f"tokens: {len(a)} vs {len(b)} readouts; identical prefix {same}/{n}", end="")
    if same < n:
        top = sorted(a[same][0])[-2:]
        print(f"; first divergence at readout {same}: ref {a[same][1]} other {b[same][1]}, ref top-2 margin {top[1] - top[0]:.4f}")
    else:
        print(" (identical)")
    # logits are comparable while the inputs were identical: readouts 0..same
    m = min(same + 1, n)
    rels, agree = [], 0
    for i in range(m):
        x, y = a[i][0], b[i][0]
        dd = sum((q - p) * (q - p) for p, q in zip(x, y))
        rr = sum(p * p for p in x)
        rels.append(math.sqrt(dd / rr) if rr > 0 else math.sqrt(dd))
        agree += argmax(x) == argmax(y)
    rels.sort()
    print(f"over the {m} readouts with identical inputs: logits rel-L2 mean {sum(rels) / m:.2e} median {rels[m // 2]:.2e} "
          f"max {rels[-1]:.2e}, argmax agree {agree}/{m}")


if __name__ == "__main__":
    main()
