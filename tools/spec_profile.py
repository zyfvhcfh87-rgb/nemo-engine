#!/usr/bin/env python3
"""spec_profile.py -- per-step cost breakdown of a nemo bench debug log (events.jsonl).

Usage: tools/spec_profile.py LOG.jsonl [LOG2.jsonl ...]

Groups decode-phase layer events by phase (decode | draft | verify | commit) and by
forward size n, and prints medians per forward/step of: forward wall time, MoE layer time
split into route wait (GPU up to the router) / io wait (arena) / host rest, readout,
mtp head calls, misses and expert union per MoE layer. Prefill is skipped.
"""
import json, sys, statistics as st
from collections import defaultdict

def med(xs):
    return st.median(xs) if xs else 0.0

def analyse(path):
    fwd = {}            # fwd id -> dict
    mtp = defaultdict(list)   # phase -> list of us per mtp call (with n)
    steps = []
    for line in open(path):
        try:
            e = json.loads(line)
        except Exception:
            continue
        ev = e.get('ev')
        if ev == 'token':
            steps.append(e)
            continue
        if ev == 'forward':
            f = fwd.setdefault(e['fwd'], {'phase': e['phase'], 'n': e['n'], 'moe': 0, 'route': 0, 'io': 0, 'miss': 0,
                                          'union': 0, 'nmoe': 0, 'readout': 0, 'other': 0})
            f['us'] = e['us']; f['phase'] = e['phase']; f['n'] = e['n']
            continue
        if ev != 'layer':
            continue
        ph = e.get('phase')
        if ph == 'prefill':
            continue
        if e['kind'] == 'mtp':
            mtp[ph].append((e['n'], e['us']))
            continue
        f = fwd.setdefault(e['fwd'], {'phase': ph, 'n': e['n'], 'moe': 0, 'route': 0, 'io': 0, 'miss': 0, 'union': 0,
                                      'nmoe': 0, 'readout': 0, 'other': 0})
        k = e['kind']
        if k == 'moe':
            f['moe'] += e['us']; f['route'] += e.get('route_us', 0); f['io'] += e.get('io_us', 0)
            f['miss'] += e.get('miss', 0); f['union'] += e.get('union', 0); f['nmoe'] += 1
        elif k == 'readout':
            f['readout'] += e['us']
        else:
            f['other'] += e['us']
    print(f'== {path}')
    groups = defaultdict(list)
    for fid, f in fwd.items():
        if f['phase'] in ('prefill',) or 'us' not in f:
            continue
        groups[(f['phase'], f['n'])].append(f)
    for (ph, n), fs in sorted(groups.items()):
        fs = fs[1:] if ph == 'decode' and len(fs) > 4 else fs   # drop the first (cold) decode forward
        print(f'  {ph:7s} n={n}: forwards {len(fs):3d} | fwd p50 {med([f["us"] for f in fs])/1e3:6.1f} ms'
              f' | moe {med([f["moe"] for f in fs])/1e3:5.1f} (route {med([f["route"] for f in fs])/1e3:5.1f}'
              f' io {med([f["io"] for f in fs])/1e3:4.1f} host {med([f["moe"]-f["route"]-f["io"] for f in fs])/1e3:4.1f})'
              f' | readout {med([f["readout"] for f in fs])/1e3:4.1f} | other {med([f["other"] for f in fs])/1e3:4.1f}'
              f' | miss/fwd {med([f["miss"] for f in fs]):4.0f} | union/layer {med([f["union"]/max(1,f["nmoe"]) for f in fs]):4.1f}')
    for ph, xs in sorted(mtp.items()):
        byn = defaultdict(list)
        for n, us in xs:
            byn[n].append(us)
        for n, us in sorted(byn.items()):
            print(f'  mtp[{ph}] n={n}: calls {len(us):3d} p50 {med(us)/1e3:5.2f} ms sum {sum(us)/1e3:7.1f} ms')
    if steps:
        us = [s['us'] for s in steps[1:]] or [s['us'] for s in steps]
        em = sum(s['emitted'] for s in steps)
        print(f'  steps {len(steps)}: p50 {med(us)/1e3:.1f} ms/step, emitted {em}, {em/len(steps):.2f} tok/step,'
              f' total {sum(s["us"] for s in steps)/1e3:.0f} ms -> {em/(sum(s["us"] for s in steps)/1e6):.2f} tok/s')

for p in sys.argv[1:]:
    analyse(p)
