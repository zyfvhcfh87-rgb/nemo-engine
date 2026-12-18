#!/usr/bin/env python3
"""Per-step cost profile of a --log-level info JSONL log (token events).

Usage: tools/specchat_steps.py LOG.jsonl [LOG2.jsonl ...]
Groups decode steps by drafted count (0 = plain step, 1 = verify n=2, 2 = verify n=3, ...) and
prints median / mean step ms, tokens per step and the cost ratio vs the plain-step median.
"""
import json
import statistics
import sys


def main(paths):
    for path in paths:
        by = {}
        with open(path) as f:
            for line in f:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get("ev") != "token" or e.get("phase") != "decode":
                    continue
                d = e.get("mtp", {}).get("drafted", 0)
                a = e.get("mtp", {}).get("accepted", 0)
                by.setdefault(d, []).append((e["us"] / 1e3, e["emitted"], a))
        base = statistics.median([x[0] for x in by[0]]) if 0 in by else None
        print(path)
        for d in sorted(by):
            xs = by[d]
            ms = [x[0] for x in xs]
            med = statistics.median(ms)
            tok = sum(x[1] for x in xs) / len(xs)
            acc = sum(x[2] for x in xs) / len(xs)
            ratio = f"{med / base:.2f}x" if base else "-"
            print(f"  drafted={d}: n={len(xs):3d} median {med:6.2f} ms mean {statistics.mean(ms):6.2f} ms "
                  f"tok/step {tok:.2f} acc/step {acc:.2f} cost {ratio}")


if __name__ == "__main__":
    main(sys.argv[1:])
