#!/usr/bin/env python3
"""Prefill MoE layer stats from a nemo-diag-v1 JSONL log (debug level).
usage: tools/prefill_moe_stats.py LOG.jsonl [LOG2.jsonl ...]"""
import json, sys
from collections import defaultdict

def pct(v, q):
    v = sorted(v)
    if not v: return 0.0
    i = min(len(v) - 1, max(0, int(round(q / 100.0 * (len(v) - 1)))))
    return v[i]

for path in sys.argv[1:]:
    ev = [json.loads(l) for l in open(path)]
    phase = {e['name']: e for e in ev if e['ev'] == 'phase'}
    init = next((e for e in ev if e['ev'] == 'init'), {})
    lay = [e for e in ev if e['ev'] == 'layer' and e.get('phase') == 'prefill']
    moe = [e['us'] / 1000 for e in lay if e['kind'] == 'moe']
    fw = [e for e in ev if e['ev'] == 'forward' and e.get('phase') == 'prefill']
    kinds = defaultdict(float)
    for e in lay: kinds[e['kind']] += e['us'] / 1000
    p = phase.get('prefill', {})
    print(f"== {path}")
    print(f"init {init.get('init_us', 0)/1000:.0f} ms | prefill {p.get('us', 0)/1000:.1f} ms ({p.get('tok_s', 0):.1f} tok/s)"
          f" | decode {phase.get('decode', {}).get('tok_s', 0):.2f} tok/s")
    print(f"prefill moe layers n={len(moe)} p50 {pct(moe,50):.1f} p95 {pct(moe,95):.1f} p99 {pct(moe,99):.1f} "
          f"max {max(moe) if moe else 0:.1f} ms | sum {sum(moe):.0f} ms")
    print("forwards ms:", [round(e['us'] / 1000) for e in fw])
    print("layer sums ms:", {k: round(v) for k, v in kinds.items()})
    top = sorted((e for e in lay if e['kind'] == 'moe'), key=lambda e: -e['us'])[:5]
    print("top moe:", [(e['fwd'], e['id'], round(e['us'] / 1000, 1)) for e in top])
    a = p.get('arena')
    if a: print("arena(prefill):", {k: a[k] for k in ('hits', 'misses', 'prefetch_issued', 'prefetch_hits', 'evictions', 'bytes_read', 'exhausted', 'io_errors') if k in a})
