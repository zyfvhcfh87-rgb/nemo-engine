#!/usr/bin/env python3
"""Summarize a NEMO_CB_TRACE command-buffer timeline (experts-gap round).

Usage: python3 tools/cb_trace.py trace.csv [--calls 10] [--steps 63]

Rows = committed command buffers in commit order. Decode MoE layers are recognised by their
experts-only command buffer (1 op, 1 experts op, `--calls` expert calls). Per such cb:
  dur      = GPUEndTime - GPUStartTime of the experts-only cb
  gap_in   = its GPUStartTime - the previous cb's GPUEndTime   (GPU bubble before experts)
  gap_out  = next cb's GPUStartTime - its GPUEndTime            (bubble after experts)
  late     = its commit time - previous cb's GPUEndTime (> 0: the GPU had drained before the
             host committed the experts cb, i.e. the host routing was on the critical path)
Also: decode step GPU busy vs wall (sum of cb durations vs first start..last end per step), and the
inter-step GPU idle (gaps > 150 us) split into host wake (GPU end -> wait() returns), host work
(-> next commit) and commit -> GPU start.
"""
import csv
import signal
import statistics as st
import sys


def pct(v, p):
    v = sorted(v)
    if not v:
        return float("nan")
    return v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))]


def decode_region(rows, calls, steps):
    """cbs after the last prefill experts op (expert_calls > calls): the decode steps."""
    last = max(i for i, r in enumerate(rows) if r["expert_calls"] > calls)
    reg = rows[last + 1:]
    busy = sum(r["gpu_end_s"] - r["gpu_start_s"] for r in reg) * 1e3
    gaps = [(reg[i]["gpu_start_s"] - reg[i - 1]["gpu_end_s"]) * 1e6 for i in range(1, len(reg))]
    span = (reg[-1]["gpu_end_s"] - reg[0]["gpu_start_s"]) * 1e3
    small = [g for g in gaps if g <= 20]
    print(f"decode region ({steps} steps): {len(reg)/steps:.1f} cbs/step, GPU busy {busy/steps:.3f} ms/step, span "
          f"{span/steps:.3f} ms/step, gaps <= 20 us {sum(small)/1e3/steps:.3f} ms/step, gaps > 20 us "
          f"{sum(g for g in gaps if g > 20)/1e3/steps:.3f} ms/step ({sum(1 for g in gaps if g > 20)/steps:.2f}/step)")
    idle = [(a, b) for a, b in zip(reg, reg[1:]) if b["gpu_start_s"] - a["gpu_end_s"] > 150e-6 and a["done_s"] > 0]
    if idle:
        med = lambda f: st.median([f(a, b) for a, b in idle]) * 1e6
        print(f"  inter-step idle: {len(idle)/steps:.2f}/step, median {med(lambda a, b: b['gpu_start_s'] - a['gpu_end_s']):.1f} us"
              f" = wake {med(lambda a, b: a['done_s'] - a['gpu_end_s']):.1f} + host {med(lambda a, b: b['commit_s'] - a['done_s']):.1f}"
              f" + commit->start {med(lambda a, b: b['gpu_start_s'] - b['commit_s']):.1f} us (medians)")
    ex = [r for r in reg if r["experts_ops"] > 0]
    if ex:
        print(f"  cbs holding experts ops: {len(ex)/steps:.1f}/step; experts-only cbs {sum(1 for r in ex if r['ops'] == 1)/steps:.2f}/step")


def main():
    path = sys.argv[1]
    calls = 10
    if "--calls" in sys.argv:
        calls = int(sys.argv[sys.argv.index("--calls") + 1])
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({k: (float(v) if "." in v else int(v)) for k, v in r.items()})
    rows.sort(key=lambda r: r["ticket"])
    steps = 63
    if "--steps" in sys.argv:
        steps = int(sys.argv[sys.argv.index("--steps") + 1])
    decode_region(rows, calls, steps)
    dur, gin, gout, late = [], [], [], []
    idx = [i for i, r in enumerate(rows)
           if r["ops"] == 1 and r["experts_ops"] == 1 and r["expert_calls"] == calls and 0 < i < len(rows) - 1]
    for i in idx:
        r, p, n = rows[i], rows[i - 1], rows[i + 1]
        dur.append((r["gpu_end_s"] - r["gpu_start_s"]) * 1e6)
        gin.append((r["gpu_start_s"] - p["gpu_end_s"]) * 1e6)
        gout.append((n["gpu_start_s"] - r["gpu_end_s"]) * 1e6)
        late.append((r["commit_s"] - p["gpu_end_s"]) * 1e6)
    if not dur:
        print("no decode experts cbs found")
        return
    print(f"decode experts-only cbs: {len(dur)} ({len(dur)/28:.1f} steps x 28)")
    for name, v in (("dur", dur), ("gap_in", gin), ("gap_out", gout), ("late", late)):
        print(f"  {name:8s} us: median {st.median(v):8.2f}  mean {st.mean(v):8.2f}  p10 {pct(v,.1):8.2f}  p90 {pct(v,.9):8.2f}")
    nlate = sum(1 for x in late if x > 0)
    print(f"  experts cb committed after the GPU drained: {nlate}/{len(late)}  (mean late>0: "
          f"{st.mean([x for x in late if x > 0]) if nlate else 0:.1f} us)")
    print(f"  per step: experts cb dur sum {st.median(dur)*28/1000:.3f} ms (median x 28), "
          f"mean x 28 = {st.mean(dur)*28/1000:.3f} ms; bubbles in+out mean x 28 = "
          f"{(st.mean(gin)+st.mean(gout))*28/1000:.3f} ms")
    # all cb gaps over the decode region (first to last experts cb)
    lo, hi = idx[0] - 1, idx[-1] + 2
    gaps = [(rows[i]["gpu_start_s"] - rows[i - 1]["gpu_end_s"]) * 1e6 for i in range(lo + 1, hi)]
    busy = sum((rows[i]["gpu_end_s"] - rows[i]["gpu_start_s"]) for i in range(lo, hi)) * 1e3
    span = (rows[hi - 1]["gpu_end_s"] - rows[lo]["gpu_start_s"]) * 1e3
    nsteps = len(dur) / 28
    print(f"decode region: {hi-lo} cbs, GPU busy {busy/nsteps:.3f} ms/step of span {span/nsteps:.3f} ms/step, "
          f"gaps sum {sum(gaps)/1e3/nsteps:.3f} ms/step (median gap {st.median(gaps):.2f} us, "
          f"{len(gaps)/nsteps:.1f} cb boundaries/step)")
    pos = [g for g in gaps if g > 0]
    print(f"  gaps > 0: {len(pos)/nsteps:.1f}/step sum {sum(pos)/1e3/nsteps:.3f} ms/step; gaps > 20 us: "
          f"{sum(1 for g in gaps if g > 20)/nsteps:.1f}/step sum {sum(g for g in gaps if g > 20)/1e3/nsteps:.3f} ms/step")


if __name__ == "__main__":
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    main()
