#!/usr/bin/env python3
"""densewide_kev.py -- per-shape decode cost of the dense matmuls from a kernel-events log.

Usage: tools/densewide_kev.py LOG.jsonl [LOG2.jsonl ...]

Groups decode-phase (n == 1, phase decode) `matmul_*` kernel events by (name, rows, cols),
drops the first decode forward (cold), and prints per shape: calls/step, median and mean us
per call, weight bytes per call (int8/fp8 codes + f32 scales: i8 1 per 128 cols, fp8 1 per
32 cols), effective GB/s, and ms/step; plus per-kind totals and the other ops' ms/step.
"""
import json, sys, statistics as st
from collections import defaultdict


def wbytes(name, r, c):
    if name == 'matmul_i8':
        return r * c + r * (c // 128) * 4
    if name == 'matmul_fp8':
        return r * c + r * (c // 32) * 4
    if name == 'matmul_bf16':
        return r * c * 2
    return r * c * 4


def analyse(path):
    ev = defaultdict(list)       # (name, r, c) -> [us]
    gbytes = {}                  # group key -> weight bytes (event field wb)
    other = defaultdict(float)   # name -> total us (decode)
    fwds = set()
    first = None
    for line in open(path):
        try:
            e = json.loads(line)
        except Exception:
            continue
        if e.get('ev') != 'kernel' or e.get('phase') != 'decode':
            continue
        f = e['fwd']
        if first is None:
            first = f
        if f == first:
            continue
        fwds.add(f)
        if e['name'] == 'matmul_group' and e.get('n') == 1:
            ev[(e['name'] + ':' + e['kind'] + '/k%d' % e.get('k', 0), e.get('r', 0), e.get('c', 0))].append(e['us'])
            gbytes[(e['name'] + ':' + e['kind'] + '/k%d' % e.get('k', 0), e.get('r', 0), e.get('c', 0))] = e.get('wb', 0)
        elif e['name'].startswith('matmul_') and e.get('n') == 1:
            ev[(e['name'], e.get('r', 0), e.get('c', 0))].append(e['us'])
        else:
            other[e['name']] += e['us']
    steps = max(1, len(fwds))
    print(f'== {path}: {steps} decode forwards')
    print(f'{"kernel":22s} {"rows":>7s} {"cols":>6s} {"calls/st":>8s} {"med us":>8s} {"mean us":>8s} {"MB/call":>8s} {"GB/s":>6s} {"ms/step":>8s}')
    tot = defaultdict(lambda: [0.0, 0.0])
    for (name, r, c), us in sorted(ev.items(), key=lambda kv: -sum(kv[1])):
        b = gbytes.get((name, r, c)) or wbytes(name, r, c)
        mean = sum(us) / len(us)
        ms = sum(us) / steps / 1000
        tot[name][0] += ms
        tot[name][1] += b * len(us) / steps
        print(f'{name:22s} {r:7d} {c:6d} {len(us)/steps:8.2f} {st.median(us):8.1f} {mean:8.2f} {b/1e6:8.2f} {b/mean/1e3:6.0f} {ms:8.3f}')
    for name, (ms, b) in sorted(tot.items()):
        print(f'TOTAL {name:22s} {ms:7.3f} ms/step  {b/1e9:6.3f} GB/step  {b/ms/1e6:6.0f} GB/s')
    print('other ops ms/step: ' + ', '.join(f'{k} {v/steps/1000:.3f}' for k, v in sorted(other.items(), key=lambda kv: -kv[1])))


for p in sys.argv[1:]:
    analyse(p)
