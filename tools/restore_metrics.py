#!/usr/bin/env python3
"""Convert completed restore_sweep.py runs into per-trial CSV and median [range] tables."""
import csv
import json
import sys
from pathlib import Path
from statistics import median


def read(p):
    return json.loads(p.read_text())


def row(meta):
    m = read(meta)
    s = read(meta.with_suffix(".json"))
    events = [json.loads(line) for line in meta.with_suffix(".jsonl").read_text().splitlines()]
    init, = [e for e in events if e["ev"] == "init"]
    pre, = [e for e in events if e["ev"] == "phase" and e["name"] == "prefill"]
    bench, = [e for e in events if e["ev"] == "bench"]
    steps = [e["us"] for e in events if e["ev"] == "token"]
    assert len(steps) == s["generated_tokens"] - 1
    w = s["arena_warm"]
    a = init["arena"]
    res = init["residency"]
    start = (events[0]["wall_epoch_us"] - m["start_us"]) / 1e6
    assert 0 <= start < 2
    rate = lambda x: x / 1e3
    r = dict(run=meta.stem, pct=m["pct"], rep=m["rep"], start_epoch_us=m["start_us"],
             restore_slots=w["restored"], restore_GB=w["warm_bytes"]/1e9,
             capacity=init["gpu_memory"]["arena_bytes"], slots=a["slots"],
             launcher_s=start, init_s=init["init_us"]/1e6, ready_s=start + init["t"]/1e6,
             bench_s=start + bench["t"]/1e6, dense_s=res["warm_us"]/1e6,
             submit_ms=w["restore_ms"], wait_s=rate(w["wait_ms"]), residency_s=res["us"]/1e6,
             reload_ttft_s=start + pre["t"]/1e6, ttft_s=rate(s["ttft_ms"]),
             pre_s=rate(s["prefill_ms"]), dec_s=rate(s["decode_ms"]),
             pp=s["prefill_tok_s"], tg=s["decode_tok_s"], p95_ms=s["ms_per_token"]["p95"],
             engine_s=rate(s["wall_ms"]), wall_s=m["elapsed"],
             total_GB=(s["arena"]["bytes_read"] + w["warm_bytes"])/1e9,
             peak_GB=s["peak"]["footprint"]/1e9,
             init_dense_pct=100*init["mmap"]["dense_resident_frac"],
             init_experts_pct=100*init["mmap"]["experts_resident_frac"])
    outstanding = 0
    r["work_s"] = r["pre_s"] + r["dec_s"]
    for window, values in (("early8", steps[:8]), ("after8", steps[8:])):
        if values:
            r[window] = 1e6 * len(values) / sum(values)
    for phase, end, before in (("pre", pre["arena"], {}), ("dec", s["arena"], pre["arena"])):
        def delta(key):
            return end[key] - before.get(key, 0)
        hits, misses, pf = delta("hits"), delta("misses"), delta("prefetch_issued")
        size = a["slot_bytes"]
        count, remainder = divmod(delta("bytes_read"), size)
        # Demand-miss waves also issue reads outside ExpertArena::request().
        # A prefetch issued in prefill may complete during decode. Keep issue
        # and completion counts distinct, then reconcile over the whole run.
        outstanding += misses + pf - count
        assert not remainder and outstanding >= 0, (meta, phase, count, misses, pf)
        r.update({phase + "_" + k: v for k, v in dict(
            hit_pct=100*hits/(hits+misses), hits=hits, demand=misses, pf=pf,
            demand_GB=misses*size/1e9, pf_GB=pf*size/1e9, issued=misses+pf,
            issued_GB=(misses+pf)*size/1e9, reads=count, pending=outstanding,
            GB=delta("bytes_read")/1e9, requested=delta("demand_issued"),
            waste=delta("prefetch_wasted"), wait_us=delta("wait_us")).items()})
    assert outstanding == 0, (meta, "unreconciled reads", outstanding)
    r["swap_before"] = m["before"]
    r["swap_after"] = m["after"]
    return r


def collect(d):
    return sorted([row(p) for p in d.glob("*.meta")], key=lambda r:r["start_epoch_us"])


def stats(rows, pct, k):
    v = [r[k] for r in rows if r["pct"] == pct]
    return median(v), min(v), max(v)


def write(d):
    rows = collect(d)
    if not rows:
        raise ValueError(f"No completed runs in {d}")
    with (d / "trials.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (d / "ranges.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["pct", "metric", "median", "minimum", "maximum"])
        for pct in sorted({r["pct"] for r in rows}):
            for k,v in rows[0].items():
                if isinstance(v,(int,float)) and k not in ("rep", "pct", "start_epoch_us"):
                    writer.writerow([pct,k,*stats(rows,pct,k)])
    print(d, len(rows), "runs")


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) < 2:
        sys.exit("usage: python3 tools/restore_metrics.py DIRECTORY ... (assertions required)")
    for directory in sys.argv[1:]:
        write(Path(directory))
