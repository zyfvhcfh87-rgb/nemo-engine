#!/usr/bin/env python3
"""Offline policy simulation for --spec auto MTP gating / adaptive depth 2.

Input: MTP-always traces (token events with mtp.src/q1/q2/drafted/accepted, d2 always drafted),
collected with NEMO_AUTO_GATE=1 NEMO_AUTO_THR=-1 NEMO_AUTO_NODEFER=1 --mtp2-thresh 0.001
--mtp2-q2-thresh 0 (tools/specchat_ab.sh ... --log-level info --log-file tr_<class>_<temp>_<seed>.jsonl).
Each MTP step gives (q1, q2, a1, a2|a1) at a token position. A policy walks the token positions:
plain step (1 token, cost c0 (+pen after the first MTP use: arena churn)), MTP d1 (1 + a1 tokens,
cost c1) or MTP d2 (1 + a1 + a1*a2, cost c2), using the gate state machine of model.cpp; the
outcome at a position is the trace's MTP step covering it. Costs: per-class medians (ms).
Ranks policies by simulated tok/s relative to plain; the live runs are the real measurement.

Usage: tools/specchat_sim.py COSTS.json TRACE.jsonl...
"""
import bisect
import itertools
import json
import os
import re
import sys
from collections import defaultdict


def load(path):
    steps = []
    base = None
    with open(path) as f:
        for line in f:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("ev") != "token" or e.get("phase") != "decode":
                continue
            start = e["pos"] - e["emitted"]
            if base is None:
                base = start
            m = e.get("mtp", {})
            if m.get("src") != "m" or m.get("drafted", 0) != 2:
                continue
            a = m.get("accepted", 0)
            steps.append((start - base, m.get("q1", 0.0), m.get("q2", 0.0), 1 if a >= 1 else 0, 1 if a >= 2 else 0))
    return steps


def simulate(steps, c, pol, greedy, deferred, ntok=127):
    c0, c1, c2, cd2 = c["c0"], c["c1"], c["c2"], c.get("cd2", 2.5)
    pen = pol.get("pen", 0.02) * c0
    cooldown = pol.get("cooldown", 64)
    t1, t2 = pol["t1"], pol["t2"]
    r1, r2 = pol.get("r1", 1.58), pol.get("r2", 2.1)
    alpha, prior = pol.get("alpha", 0.2), pol.get("prior", 1.1)
    time = tok = 0.0
    step = 0
    active = not deferred
    cd_until = cooldown if deferred else 0
    acc_ema, q_ema, gain, obs, fail = 0.62, 0.45, prior, 0, 0
    used = False
    last_plain = False
    starts = [x[0] for x in steps]
    pos = 0
    while pos < ntok:
        i = max(0, bisect.bisect_right(starts, pos) - 1)
        _, q1, q2, a1, a2 = steps[i]
        step += 1
        if not active and step >= cd_until:
            active, acc_ema, q_ema, gain, obs = True, 0.62, 0.45, prior, 0
        if not active:
            time += c0 + (pen if used else 0.0)
            tok += 1
            pos += 1
            last_plain = True
            continue
        if obs == 0 and q1 < 0.30 and not greedy:
            time += c0 + 4.0
            tok += 1
            pos += 1
            active, cd_until = False, step + cooldown
            continue
        if not used or last_plain:
            time += pol.get("probe_ms", 3.3)   # first MTP step after plain steps: cold MTP layer
        used = True
        last_plain = False
        qq1, qq2 = (1.0, 1.0) if greedy else (q1, q2)
        d2_ok = (t1 > 0 and qq1 >= t1 and obs >= pol.get("d2_obs", 0) and acc_ema >= pol.get("d2_acc", 0.0))
        if d2_ok and qq2 >= t2:
            time += c2
            n = 1 + a1 + a1 * a2
            nd = 2
        else:
            time += c1 + (cd2 if d2_ok else 0.0)
            n = 1 + a1
            nd = 1
        tok += n
        pos += n
        acc_ema = 0.65 * acc_ema + 0.35 * a1
        q_ema = 0.65 * q_ema + 0.35 * qq1
        obs += 1
        if pol.get("signal") == "d1":
            g = (1 + a1) / r1
        else:
            g = n / (r2 if nd == 2 else r1)
        gain = (1 - alpha) * gain + alpha * g
        disable = False
        if pol["gate"] == 1:
            if obs >= pol.get("min_obs", 4) and gain < pol.get("thr", 0.95):
                disable = True
            elif obs >= 16 and gain >= 1.0:
                fail = 0
        else:
            low = True if greedy else q_ema < 0.42
            disable = acc_ema < 0.55 and low and (not greedy or obs >= 4)
        if disable:
            mult = 1
            if pol.get("backoff", 1) > 1:
                mult = min(1 << min(fail, 8), pol["backoff"])
                fail += 1
            active, cd_until = False, step + cooldown * mult
    return 1000.0 * tok / time if time else 0.0, 1000.0 / c0


def policies():
    pols = {"auto0 (b002680)": dict(gate=0, t1=0.6, t2=0.35)}
    pols["E"] = dict(gate=1, t1=0.6, t2=0.35, thr=0.9, alpha=0.2, min_obs=4, d2_acc=0.7, backoff=4, prior=1.1,
                     nodefer=True)
    pols["E2"] = dict(gate=1, t1=0.6, t2=0.35, thr=0.92, alpha=0.2, min_obs=4, d2_acc=0.7, d2_obs=3, backoff=2,
                      prior=1.05, nodefer=True, signal="d1")
    grid = itertools.product(["d1", "tok"], [0.88, 0.92, 0.96], [0.15, 0.25], [4, 6], [1.05, 1.15], [32, 64],
                             [1, 2, 4], [0.0, 0.7], [0, 3], [True, False])
    for sig, thr, alpha, mo, prior, cd, bo, d2a, d2o, nd in grid:
        name = f"{sig} thr{thr} a{alpha} mo{mo} p{prior} cd{cd} bo{bo} acc{d2a} o{d2o} {'nodef' if nd else 'def'}"
        pols[name] = dict(gate=1, t1=0.6, t2=0.35, thr=thr, alpha=alpha, min_obs=mo, d2_acc=d2a, d2_obs=d2o,
                          backoff=bo, prior=prior, nodefer=nd, signal=sig, cooldown=cd)
    return pols


def main():
    costs = json.load(open(sys.argv[1]))
    traces = defaultdict(list)
    for p in sys.argv[2:]:
        m = re.match(r"tr_(\w+?)_([\d.]+)_(\d+)\.jsonl", os.path.basename(p))
        if not m:
            continue
        s = load(p)
        if s:
            traces[(m.group(1), m.group(2))].append(s)
    pols = policies()
    if os.environ.get("POLS"):
        pols = {k: v for k, v in pols.items() if any(x in k for x in os.environ["POLS"].split(","))}
    keys = sorted(traces.keys(), key=lambda k: (k[1], k[0]))
    out = []
    for name, pol in pols.items():
        rel = []
        for (cls, temp) in keys:
            c = costs[cls]
            deferred = cls in ("prose", "en") and not pol.get("nodefer", False)
            r = [simulate(s, c, pol, temp == "0", deferred) for s in traces[(cls, temp)]]
            rel.append(sum(x[0] for x in r) / len(r) / r[0][1])
        samp = [r for k, r in zip(keys, rel) if k[1] != "0"]
        out.append((min(samp), sum(samp) / len(samp), name, rel))
    out.sort(key=lambda x: -(x[0] * 2 + x[1]))
    print("policy".ljust(62) + "".join(f"{k[0]}@{k[1]}({len(traces[k])})".rjust(14) for k in keys) + "  worst  mean")
    top = int(os.environ.get("TOP", "30"))
    fixed = [o for o in out if o[2] in ("auto0 (b002680)", "E", "E2")]
    for w, mean, name, rel in fixed + out[:top]:
        print(name.ljust(62) + "".join(f"{r:14.3f}" for r in rel) + f"  {w:.3f}  {mean:.3f}")


if __name__ == "__main__":
    main()
