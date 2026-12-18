#!/usr/bin/env python3
"""Summarize specchat_rounds TSV: per (class, config) median-over-rounds per seed, then mean over seeds.
Usage: tools/specchat_table.py FILE.tsv [baseline_label]"""
import statistics
import sys
from collections import defaultdict

rows = [l.rstrip("\n").split("\t") for l in open(sys.argv[1]) if l.strip()]
base = sys.argv[2] if len(sys.argv) > 2 else "plain"
d = defaultdict(list)
order_c, order_l = [], []
for r in rows:
    if len(r) < 17:
        continue
    rnd, lab, cls, temp, seed = r[0], r[1], r[2], r[3], r[4]
    tps, tpst, acc = float(r[5]), float(r[6]), float(r[7])
    mtp, mtp2, plain, lk, cd = (int(x) for x in r[9:14])
    p50 = float(r[15])
    d[(cls, lab, seed)].append((tps, tpst, acc, mtp, mtp2, plain, lk, cd, p50))
    if cls not in order_c: order_c.append(cls)
    if lab not in order_l: order_l.append(lab)
print(f"{'class':7} {'config':10} {'tok/s per seed (median of rounds)':38} {'mean':>7} {'vs '+base:>8} {'tok/step':>8} {'acc':>6} {'mtp/mtp2/plain/lk/cd':>22} n")
for c in order_c:
    bm = None
    for lab in order_l:
        seeds = sorted({k[2] for k in d if k[0] == c and k[1] == lab})
        if not seeds:
            continue
        med = [statistics.median(x[0] for x in d[(c, lab, s)]) for s in seeds]
        mean = statistics.mean(med)
        if lab == base:
            bm = mean
        allr = [x for s in seeds for x in d[(c, lab, s)]]
        tpst = statistics.mean(x[1] for x in allr)
        acc = statistics.mean(x[2] for x in allr)
        beh = "/".join(f"{statistics.mean(x[i] for x in allr):.0f}" for i in (3, 4, 5, 6)) + f"/{statistics.mean(x[7] for x in allr):.1f}"
        rel = f"{mean / bm:.3f}x" if bm else "-"
        print(f"{c:7} {lab:10} {' / '.join(f'{m:6.1f}' for m in med):38} {mean:7.1f} {rel:>8} {tpst:8.2f} {acc:6.3f} {beh:>22} {len(allr)}")
