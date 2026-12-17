#!/usr/bin/env python3
"""Build DIAGNOSTIC_SUMMARY.md for one live_diag run directory (python stdlib only).

usage: diag_summary.py RUN_DIR [--out FILE]

Reads (all optional except events.jsonl, and even that may be missing/truncated):
  events.jsonl      nemo JSONL event log (schema nemo-diag-v1, src/diag/log.hpp)
  summary.json      nemo exit summary (else: last JSON line of stdout.txt)
  stdout.txt / stderr.txt
  preflight.json    harness pre-flight snapshot (memory, swap, disk, heavy processes)
  postflight.json   the same after the run
  samples.jsonl     periodic samples (vm_stat, memory_pressure, swap, nemo RSS)
  harness.json      command line, exit code, wall start/end

Section headings are a contract (tests/test_diag.py checks them); REPORT-diag.md section 2
defines each one. Percentiles are nearest-rank, so p50 <= p95 <= p99 <= max always holds.
"""
import bisect
import json
import math
import os
import sys
from collections import OrderedDict, defaultdict

SECTIONS = [
    "## 0. Verdict",
    "## 1. Run",
    "## 2. Pre-flight contamination",
    "## 3. Init",
    "## 4. Throughput and per-token latency",
    "## 5. Top-10 slowest steps",
    "## 6. Latency percentiles per layer",
    "## 7. Latency percentiles per kernel",
    "## 8. Expert arena",
    "## 9. MTP speculation",
    "## 10. Peak memory from logs",
    "## 11. Memory-pressure timeline",
    "## 12. Warn / error inventory",
    "## 13. Files",
]


# ----------------------------------------------------------------------------- helpers
def pct(vals, q):
    """Nearest-rank percentile (q in 0..100) of a non-empty list."""
    if not vals:
        return None
    s = sorted(vals)
    k = max(1, min(len(s), int(math.ceil(q / 100.0 * len(s)))))
    return s[k - 1]


def fmt(x, nd=2, unit=""):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}f}{unit}"
    return f"{x}{unit}"


def mb(b):
    return None if b is None else b / 1e6


def human_bytes(b):
    if b is None:
        return "n/a"
    for u, d in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if abs(b) >= d:
            return f"{b / d:.2f} {u}"
    return f"{b} B"


def load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def load_jsonl(path):
    rows, bad = [], 0
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    bad += 1
    except OSError:
        return None, 0
    return rows, bad


# layer / kernel events (the bulk of a debug log) are kept as compact tuples, not dicts:
#   layer  (t, phase_group, kind, id, us)        kernel  (t, phase_group, name, kind, id, us)
def load_events(path):
    events, layers, kernels, bad = [], [], [], 0
    try:
        f = open(path, encoding="utf-8", errors="replace")
    except OSError:
        return events, layers, kernels, 0
    with f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except ValueError:
                bad += 1
                continue
            ev = e.get("ev")
            if ev == "layer":
                layers.append((e.get("t", 0), phase_group(e.get("phase")), e.get("kind"), e.get("id"), e.get("us", 0)))
            elif ev == "kernel":
                kernels.append((e.get("t", 0), phase_group(e.get("phase")), e.get("name"), e.get("kind"), e.get("id"), e.get("us", 0)))
            else:
                events.append(e)
    return events, layers, kernels, bad


def quarters(seq):
    """Split into 4 contiguous parts on i*n//4 boundaries (no remainder dropped)."""
    n = len(seq)
    return [seq[i * n // 4:(i + 1) * n // 4] for i in range(4) if (i + 1) * n // 4 > i * n // 4]


def read_text(path, limit=None):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            s = f.read()
    except OSError:
        return None
    if limit and len(s) > limit:
        s = "...[truncated]...\n" + s[-limit:]
    return s


def last_json_line(text):
    if not text:
        return None
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return None


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |")
    return "\n".join(out)


def stats_row(vals):
    """count, p50, p95, p99, max, mean, total (all in the unit of vals)."""
    if not vals:
        return [0, None, None, None, None, None, None]
    return [len(vals), pct(vals, 50), pct(vals, 95), pct(vals, 99), max(vals), sum(vals) / len(vals), sum(vals)]


GEN_PHASES = {"decode", "draft", "verify", "commit"}


def phase_group(p):
    return "prefill" if p == "prefill" else ("generate" if p in GEN_PHASES else (p or "?"))


# ----------------------------------------------------------------------------- main
def build(run_dir):
    P = lambda n: os.path.join(run_dir, n)  # noqa: E731
    events, layers, kernels, bad_lines = load_events(P("events.jsonl"))
    stdout_txt = read_text(P("stdout.txt"))
    stderr_txt = read_text(P("stderr.txt"))
    pre = load_json(P("preflight.json")) or {}
    post = load_json(P("postflight.json")) or {}
    harness = load_json(P("harness.json")) or {}
    samples, bad_samples = load_jsonl(P("samples.jsonl"))
    samples = samples or []

    by = defaultdict(list)
    for e in events:
        by[e.get("ev", "?")].append(e)
    # exit summary: summary.json, else the log's own summary event, else stdout's last JSON line
    summary = load_json(P("summary.json")) or ((by.get("summary") or [None])[-1]) or last_json_line(stdout_txt) or {}
    log_open = (by.get("log_open") or [{}])[0]
    init = (by.get("init") or [{}])[0]
    wall0 = log_open.get("wall_epoch_us")
    tokens = by.get("token", [])
    warns = by.get("warn", [])
    errors = by.get("error", [])
    phases = by.get("phase", [])

    md = []
    w = md.append
    run_id = os.path.basename(os.path.abspath(run_dir))
    w(f"# DIAGNOSTIC SUMMARY — {run_id}\n")
    w("Generated by `tools/diag_summary.py` from the files in this directory. "
      "Times: µs in the log, ms here unless noted. Percentiles are nearest-rank.\n")

    # ---------------------------------------------------------------- derived quantities
    # Stutter is judged on RAW step time: with MTP a step costs ~the same whether it emits 1 or
    # 4 tokens, so per-token time would rank low-acceptance steps as "stalls".
    step_ms = [t.get("us", 0) / 1e3 for t in tokens]
    tok_ms = [t.get("us_per_tok", t.get("us", 0)) / 1e3 for t in tokens]
    p50 = pct(step_ms, 50)
    p99 = pct(step_ms, 99)
    hits = sum(t.get("arena", {}).get("hits", 0) for t in tokens)
    misses = sum(t.get("arena", {}).get("misses", 0) for t in tokens)
    s_arena = summary.get("arena") or {}
    tot_h, tot_m = s_arena.get("hits"), s_arena.get("misses")
    if tot_h is None and tokens:
        tot_h, tot_m = tokens[-1].get("hits_total"), tokens[-1].get("misses_total")
    run_hit = (tot_h / (tot_h + tot_m)) if tot_h is not None and (tot_h + tot_m) > 0 else None
    flagged = [p for p in pre.get("processes", []) if p.get("flagged")]
    free = [s.get("mem_free_pct") for s in samples if isinstance(s.get("mem_free_pct"), (int, float))]
    swap_pre = (pre.get("swap") or {}).get("used_mb")
    swap_post = (post.get("swap") or {}).get("used_mb")
    swap_delta = (swap_post - swap_pre) if (swap_pre is not None and swap_post is not None) else None
    status = summary.get("status") or ("crash?" if events else "no log")
    exit_code = harness.get("exit_code", summary.get("exit_code"))

    # ---------------------------------------------------------------- 0. verdict
    w(SECTIONS[0] + "\n")
    flags = []
    if status != "ok":
        flags.append(f"run status **{status}**" + (f": {summary.get('error')}" if summary.get("error") else ""))
    if errors:
        flags.append(f"{len(errors)} error event(s)")
    if p50 and p99 and p99 > 2.0 * p50:
        flags.append(f"stutter: step p99/p50 = {p99 / p50:.1f}x")
    if summary.get("slow_steps"):
        flags.append(f"{summary.get('slow_steps')} slow step(s) flagged by the engine")
    if flagged:
        flags.append(f"{len(flagged)} contaminating process(es) at pre-flight")
    if free and min(free) < 20:
        flags.append(f"memory free dipped to {min(free)}%")
    if swap_delta is not None and swap_delta > 64:
        flags.append(f"swap grew by {swap_delta:.0f} MB")
    if run_hit is not None and run_hit < 0.5 and tokens:
        flags.append(f"arena hit-rate only {100 * run_hit:.1f}%")
    w(table(["item", "value"], [
        ["status", status],
        ["exit code", exit_code if exit_code is not None else "n/a"],
        ["generated tokens", summary.get("generated_tokens", len(tokens) and sum(t.get("emitted", 1) for t in tokens))],
        ["decode tok/s", fmt(summary.get("decode_tok_s"))],
        ["ms/step p50 / p99 / max", f"{fmt(p50)} / {fmt(p99)} / {fmt(max(step_ms) if step_ms else None)}"],
        ["ms/token p50 / p99", f"{fmt(pct(tok_ms, 50))} / {fmt(pct(tok_ms, 99))}"],
        ["arena hit-rate (run)", fmt(100 * run_hit, 1, "%") if run_hit is not None else "n/a"],
        ["MTP acceptance", fmt((summary.get("mtp") or {}).get("acceptance"), 3) if (summary.get("mtp") or {}).get("enabled") else "off"],
        ["min memory free", fmt(min(free), 0, "%") if free else "n/a"],
        ["swap delta", fmt(swap_delta, 1, " MB") if swap_delta is not None else "n/a"],
        ["flags", "; ".join(flags) if flags else "none"],
    ]))
    w("")

    # ---------------------------------------------------------------- 1. run
    w(SECTIONS[1] + "\n")
    rows = [
        ["command", "`" + " ".join(harness.get("argv", log_open.get("argv", []))) + "`"],
        ["engine build", log_open.get("build", "n/a")],
        ["log schema", log_open.get("schema", "n/a")],
        ["log level", log_open.get("level", "n/a")],
        ["started (wall)", harness.get("start_iso", "n/a")],
        ["wall time", fmt((summary.get("wall_ms") or 0) / 1e3, 2, " s") if summary.get("wall_ms") else "n/a"],
        ["events", f"{len(events) + len(layers) + len(kernels)} parsed, {bad_lines} unparseable line(s)"],
        ["event counts", ", ".join(f"{k} {n}" for k, n in sorted({**{k: len(v) for k, v in by.items()},
                                                                  "layer": len(layers), "kernel": len(kernels)}.items()) if n)],
    ]
    if summary.get("error"):
        rows.append(["error", summary["error"]])
    w(table(["field", "value"], rows))
    w("")

    # ---------------------------------------------------------------- 2. pre-flight
    w(SECTIONS[2] + "\n")
    if not pre:
        w("No pre-flight snapshot (`preflight.json` missing): the run was not started through `tools/live_diag.sh`.\n")
    else:
        w(table(["probe", "value"], [
            ["memory free (memory_pressure)", fmt(pre.get("mem_free_pct"), 0, "%")],
            ["pressure level (1 normal, 2 warn, 4 critical)", pre.get("pressure_level", "n/a")],
            ["swap used", fmt((pre.get("swap") or {}).get("used_mb"), 1, " MB")],
            ["physical memory", human_bytes(pre.get("hw_memsize"))],
            ["wired / compressed", f"{human_bytes(pre.get('wired_bytes'))} / {human_bytes(pre.get('compressed_bytes'))}"],
            ["weights dir disk free", fmt((pre.get("disk") or {}).get("avail_gb"), 1, " GB")],
            ["weights dir size", fmt(pre.get("weights_gb"), 2, " GB")],
        ]))
        w("")
        if flagged:
            w(f"**CONTAMINATED: {len(flagged)} process(es) matched the heavy-process list or exceed the RSS threshold.** "
              "Timings below were measured while they held memory.\n")
            w(table(["pid", "RSS", "process", "why"],
                    [[p.get("pid"), human_bytes(p.get("rss_kb", 0) * 1024), p.get("command", "")[:80], p.get("reason", "")]
                     for p in flagged]))
        else:
            w("Contamination list: **none** (no known heavy process, nothing above the RSS threshold).")
        w("")
        top = pre.get("processes", [])[:10]
        if top:
            w("Top resident processes at pre-flight:\n")
            w(table(["pid", "RSS", "process"], [[p.get("pid"), human_bytes(p.get("rss_kb", 0) * 1024), p.get("command", "")[:80]] for p in top]))
            w("")

    # ---------------------------------------------------------------- 3. init
    w(SECTIONS[3] + "\n")
    if not init:
        w("No `init` event: the engine failed before the model was loaded (see section 12).\n")
    else:
        mm, ar, kv, sc, mt = (init.get(k) or {} for k in ("mmap", "arena", "kv", "schedule", "mtp"))
        w(table(["field", "value"], [
            ["backend", init.get("backend")],
            ["weights dir", init.get("weights_dir")],
            ["dense.bin mmap", f"{human_bytes(mm.get('dense_mapped'))} (resident at start {fmt(100 * mm['dense_resident_frac'], 1, '%') if isinstance(mm.get('dense_resident_frac'), (int, float)) else 'n/a'})"],
            ["experts.bin mmap", f"{human_bytes(mm.get('experts_mapped'))} (resident at start {fmt(100 * mm['experts_resident_frac'], 1, '%') if isinstance(mm.get('experts_resident_frac'), (int, float)) else 'n/a'})"],
            ["arena budget / capacity", f"{human_bytes(ar.get('budget_bytes'))} / {human_bytes(ar.get('capacity_bytes'))}"],
            ["arena slots x slot bytes", f"{ar.get('slots')} x {human_bytes(ar.get('slot_bytes'))} (expert span {human_bytes(ar.get('expert_span_bytes'))})"],
            ["arena IO", f"{ar.get('io_threads')} thread(s), prefetch {ar.get('prefetch')}, F_NOCACHE {ar.get('reader_nocache')}"],
            ["KV budget (reserved)", f"{human_bytes(kv.get('budget_bytes'))} for {kv.get('capacity_tokens')} tokens "
                                     f"({kv.get('kv_bytes_per_token')} + {kv.get('indexer_bytes_per_token')} B/token KV + indexer)"],
            ["GDP state", human_bytes(init.get("gdp_bytes"))],
            ["schedule", f"{sc.get('blocks')} blocks: {sc.get('gdp')} GDP, {sc.get('dsa')} DSA, {sc.get('moe')} MoE, "
                         f"{sc.get('dense_ffn')} dense FFN, {sc.get('indexer')} indexer; notes {sc.get('notes')}"],
            ["pattern", f"`{sc.get('pattern')}`"],
            ["MTP", f"present {mt.get('present')}, depth {mt.get('depth')}, enabled {mt.get('enabled')}"],
            ["prefill chunk", init.get("prefill_chunk")],
            ["kernel events", init.get("kernel_events")],
            ["init time", fmt((init.get("init_us") or 0) / 1e3, 1, " ms")],
            ["RSS / footprint after init", f"{human_bytes(init.get('rss'))} / {human_bytes(init.get('footprint'))}"],
        ]))
        w("")

    # ---------------------------------------------------------------- 4. throughput
    w(SECTIONS[4] + "\n")
    pf = [p for p in phases if p.get("name") == "prefill"]
    rows = []
    for i, p in enumerate(pf):
        rows.append([f"prefill #{i + 1}", p.get("tokens"), p.get("reused", 0), fmt(p.get("us", 0) / 1e3, 1), fmt(p.get("tok_s"), 1)])
    w(table(["phase", "tokens forwarded", "reused", "ms", "tok/s"], rows) if rows else "No prefill completed.")
    w("")
    w(table(["metric", "value"], [
        ["decode tok/s (summary)", fmt(summary.get("decode_tok_s"))],
        ["prefill tok/s (summary)", fmt(summary.get("prefill_tok_s"), 1)],
        ["time to first token", fmt(summary.get("ttft_ms"), 1, " ms")],
        ["decode steps / generated tokens", f"{len(tokens)} / {summary.get('generated_tokens', 'n/a')}"],
    ]))
    w("")
    if step_ms:
        c, a, b, d, mx, mean, _ = stats_row(step_ms)
        w("Per-step latency (`token.us`, raw step wall time: the stutter metric):\n")
        w(table(["steps", "p50 ms", "p95 ms", "p99 ms", "max ms", "mean ms", "p99/p50"],
                [[c, fmt(a), fmt(b), fmt(d), fmt(mx), fmt(mean), fmt(d / a if a else None)]]))
        w("")
        c, a, b, d, mx, mean, _ = stats_row(tok_ms)
        w("Per-token latency over decode steps (`token.us_per_tok`):\n")
        w(table(["steps", "p50 ms", "p95 ms", "p99 ms", "max ms", "mean ms", "p99/p50"],
                [[c, fmt(a), fmt(b), fmt(d), fmt(mx), fmt(mean), fmt(d / a if a else None)]]))
        # quartile drift: is it getting slower over the run?
        segs = quarters(step_ms)
        w("")
        w("Drift across the run (step ms, steps split in quarters):\n")
        w(table(["quarter", "steps", "p50 ms", "p99 ms"], [[i + 1, len(s), fmt(pct(s, 50)), fmt(pct(s, 99))] for i, s in enumerate(segs)]))
    else:
        w("No decode steps recorded.")
    w("")

    # ---------------------------------------------------------------- 5. top-10 steps
    w(SECTIONS[5] + "\n")
    if tokens:
        # assign layer / kernel events to steps by time window (t - us, t]
        def window(t):
            return t["t"] - t.get("us", 0), t["t"]

        def nearest_sample(t_us):
            if not samples or wall0 is None:
                return None
            wall = (wall0 + t_us) / 1e6
            return min(samples, key=lambda s: abs(s.get("wall", 0) - wall))

        layer_ts = sorted(layers)
        kern_ts = sorted(kernels)
        lt = [e[0] for e in layer_ts]
        kt = [e[0] for e in kern_ts]

        def slowest_in(arr, keys, lo, hi):
            i, j = bisect.bisect_right(keys, lo), bisect.bisect_right(keys, hi)
            return max(arr[i:j], key=lambda e: e[-1]) if j > i else None

        med = pct(step_ms, 50) or 0
        ranked = sorted(tokens, key=lambda t: -t.get("us", 0))[:10]
        rows = []
        for t in ranked:
            lo, hi = window(t)
            sl = slowest_in(layer_ts, lt, lo, hi)
            sk = slowest_in(kern_ts, kt, lo, hi)
            sm = nearest_sample(t["t"])
            a = t.get("arena", {})
            rows.append([
                t.get("step"), t.get("pos"), t.get("emitted"), fmt(t.get("us", 0) / 1e3), fmt(t.get("us_per_tok", 0) / 1e3),
                fmt(t.get("us", 0) / 1e3 / med, 1, "x") if med else "n/a",
                a.get("misses", 0), fmt(mb(a.get("read_bytes", 0)), 2), a.get("evict", 0),
                f"{sl[2]}:{sl[3]} {sl[4] / 1e3:.2f}" if sl else "n/a",
                f"{sk[2]}@{sk[3]}:{sk[4]} {sk[5] / 1e3:.2f}" if sk else "n/a",
                fmt(sm.get("mem_free_pct"), 0, "%") if sm else "n/a",
                fmt(sm.get("swap_used_mb"), 0) if sm else "n/a",
                fmt(t["t"] / 1e6, 2),
            ])
        w(table(["step", "pos", "emitted", "step ms", "ms/tok", "x median", "arena misses", "read MB", "evict",
                 "slowest layer (ms)", "slowest kernel (ms)", "mem free", "swap MB", "t (s)"], rows))
        w("")
        w("Ranked by raw step time (`step ms`); `x median` is the stutter factor against the median step. "
          "With MTP a step emits 1..4 tokens (`emitted`), so compare steps, not ms/tok. "
          "Read: `x median` is the stutter factor. Misses/read MB high => expert streaming (NVMe/arena). "
          "Misses ~0 but slow => compute or the system (compare mem free / swap and the timeline in section 11).")
    else:
        w("No decode steps recorded.")
    w("")

    # ---------------------------------------------------------------- 6. per layer
    w(SECTIONS[6] + "\n")
    if layers:
        g = defaultdict(list)
        for e in layers:
            g[(e[1], e[2])].append(e[4] / 1e3)
        rows = []
        for (ph, k), v in sorted(g.items()):
            c, a, b, d, mx, mean, tot = stats_row(v)
            rows.append([ph, k, c, fmt(a, 3), fmt(b, 3), fmt(d, 3), fmt(mx, 3), fmt(tot, 1)])
        w("By kind (ms per layer call):\n")
        w(table(["phase", "kind", "calls", "p50", "p95", "p99", "max", "total ms"], rows))
        w("")
        g2 = defaultdict(list)
        for e in layers:
            if e[1] == "generate":
                g2[(e[2], e[3])].append(e[4] / 1e3)
        rows = []
        for (k, i), v in sorted(g2.items(), key=lambda kv: -(pct(kv[1], 99) or 0)):
            c, a, b, d, mx, mean, tot = stats_row(v)
            rows.append([k, i, c, fmt(a, 3), fmt(b, 3), fmt(d, 3), fmt(mx, 3), fmt(d / a if a else None, 1, "x")])
        if rows:
            cap = 30
            w(f"Per layer id, generation phases (decode/draft/verify/commit), sorted by p99 (ms); "
              f"top {min(cap, len(rows))} of {len(rows)}:\n")
            w(table(["kind", "layer id", "calls", "p50", "p95", "p99", "max", "p99/p50"], rows[:cap]))
    else:
        w("No `layer` events (run with `--log-level debug`).")
    w("")

    # ---------------------------------------------------------------- 7. per kernel
    w(SECTIONS[7] + "\n")
    if kernels:
        g = defaultdict(list)
        for e in kernels:
            g[(e[1], e[2])].append(e[5] / 1e3)
        grand = sum(sum(v) for v in g.values()) or 1.0
        rows = []
        for (ph, n), v in sorted(g.items(), key=lambda kv: (kv[0][0], -sum(kv[1]))):
            c, a, b, d, mx, mean, tot = stats_row(v)
            rows.append([ph, n, c, fmt(a, 3), fmt(b, 3), fmt(d, 3), fmt(mx, 3), fmt(tot, 1), fmt(100 * tot / grand, 1, "%")])
        w(table(["phase", "kernel", "calls", "p50", "p95", "p99", "max", "total ms", "share"], rows))
    else:
        w("No `kernel` events (they are on by default only for `--backend metal`; force with `--kernel-events on`, "
          "and they need `--log-level debug`).")
    w("")

    # ---------------------------------------------------------------- 8. arena
    w(SECTIONS[8] + "\n")
    if s_arena or tokens:
        acc = (tot_h or 0) + (tot_m or 0)
        w(table(["metric", "value"], [
            ["hit-rate over the run (prefill + decode)", fmt(100 * run_hit, 1, "%") if run_hit is not None else "n/a"],
            ["hits / misses (run)", f"{tot_h} / {tot_m} ({acc} fetches)"],
            ["hit-rate during decode only", fmt(100 * hits / (hits + misses), 1, "%") if hits + misses else "n/a"],
            ["prefetch issued / later hit", f"{s_arena.get('prefetch_issued', 'n/a')} / {s_arena.get('prefetch_hits', 'n/a')}"
             + (f" ({100 * s_arena['prefetch_hits'] / s_arena['prefetch_issued']:.1f}%)" if s_arena.get("prefetch_issued") else "")],
            ["evictions", s_arena.get("evictions", "n/a")],
            ["bytes read from experts.bin", human_bytes(s_arena.get("bytes_read"))],
            ["io errors / exhausted", f"{s_arena.get('io_errors', 'n/a')} / {s_arena.get('exhausted', 'n/a')}"],
        ]))
        if tokens:
            segs = quarters(tokens)
            rows = []
            for i, s in enumerate(segs):
                h = sum(t.get("arena", {}).get("hits", 0) for t in s)
                m = sum(t.get("arena", {}).get("misses", 0) for t in s)
                rb = sum(t.get("arena", {}).get("read_bytes", 0) for t in s)
                rows.append([i + 1, len(s), fmt(100 * h / (h + m), 1, "%") if h + m else "n/a", fmt(mb(rb) / len(s), 2)])
            w("")
            w("Hit-rate across the run (decode steps in quarters):\n")
            w(table(["quarter", "steps", "hit-rate", "read MB/step"], rows))
    else:
        w("No arena statistics (no run, or the model has no MoE layers).")
    w("")

    # ---------------------------------------------------------------- 9. MTP
    w(SECTIONS[9] + "\n")
    sm = summary.get("mtp") or {}
    if sm.get("enabled"):
        drafted = sum(t.get("mtp", {}).get("drafted", 0) for t in tokens)
        accepted = sum(t.get("mtp", {}).get("accepted", 0) for t in tokens)
        w(table(["metric", "value"], [
            ["acceptance rate (summary)", fmt(sm.get("acceptance"), 3)],
            ["acceptance rate (sum of token events)", fmt(accepted / drafted, 3) if drafted else "n/a"],
            ["drafted / accepted / rejected", f"{sm.get('drafted')} / {sm.get('accepted')} / {sm.get('rejected')}"],
            ["tokens per step", fmt(sm.get("tokens_per_step"), 2)],
            ["acceptance at depth 1..3", ", ".join(fmt(x, 3) for x in sm.get("acceptance_at_depth", []))],
        ]))
    else:
        w("MTP speculation was off for this run (`--mtp off`, or the model has no MTP head).")
    w("")

    # ---------------------------------------------------------------- 10. peak memory
    w(SECTIONS[10] + "\n")
    pk = summary.get("peak") or {}
    kv_peak = max([t.get("kv_bytes", 0) for t in tokens] + [p.get("kv_bytes", 0) for p in pf] + [pk.get("kv_bytes", 0) or 0])
    ar_peak = max([t.get("arena", {}).get("used_bytes", 0) for t in tokens] + [pk.get("arena_used_bytes", 0) or 0])
    gdp_peak = max([t.get("gdp_bytes", 0) for t in tokens] + [init.get("gdp_bytes", 0) or 0, pk.get("gdp_bytes", 0) or 0])
    rss_peak = max([t.get("rss", 0) for t in tokens] + [pk.get("rss", 0) or 0, init.get("rss", 0) or 0])
    fp_peak = max([t.get("footprint", 0) for t in tokens] + [pk.get("footprint", 0) or 0, init.get("footprint", 0) or 0])
    sampled_rss = [s.get("nemo_rss_kb") for s in samples if isinstance(s.get("nemo_rss_kb"), (int, float))]
    w(table(["bucket", "peak"], [
        ["KV + indexer (+ MTP KV) bytes in use", human_bytes(kv_peak)],
        ["GDP recurrent state (reserved)", human_bytes(gdp_peak)],
        ["expert arena in use", human_bytes(ar_peak)],
        ["process RSS (engine)", human_bytes(rss_peak)],
        ["process physical footprint (engine)", human_bytes(fp_peak)],
        ["process RSS (sampler, ps)", human_bytes(max(sampled_rss) * 1024) if sampled_rss else "n/a"],
    ]))
    res = (by.get("residency") or [{}])[0]
    if res:
        w("")
        w(f"mmap residency (mincore): dense.bin {fmt(100 * (res.get('dense_resident_frac_start') or 0), 1, '%')} -> "
          f"{fmt(100 * (res.get('dense_resident_frac_end') or 0), 1, '%')}, experts.bin "
          f"{fmt(100 * (res.get('experts_resident_frac_start') or 0), 1, '%')} -> {fmt(100 * (res.get('experts_resident_frac_end') or 0), 1, '%')}")
    w("")

    # ---------------------------------------------------------------- 11. memory timeline
    w(SECTIONS[11] + "\n")
    if samples:
        def col(k):
            return [s.get(k) for s in samples if isinstance(s.get(k), (int, float))]

        def mma(v, nd=1):
            return (fmt(min(v), nd), fmt(max(v), nd), fmt(sum(v) / len(v), nd)) if v else ("n/a",) * 3
        lv = col("pressure_level")
        comp = [s.get("vm", {}).get("compressor_pages") for s in samples if isinstance(s.get("vm", {}).get("compressor_pages"), (int, float))]
        pgsz = samples[0].get("page_size", 16384)
        rows = [
            ["memory free %"] + list(mma(free, 0)),
            ["swap used MB"] + list(mma(col("swap_used_mb"))),
            ["compressor MB"] + list(mma([c * pgsz / 1e6 for c in comp])),
            ["nemo RSS MB"] + list(mma([r / 1024 for r in sampled_rss])),
        ]
        w(f"{len(samples)} samples ({bad_samples} unparseable), interval ~{fmt(samples[1]['wall'] - samples[0]['wall'], 1, ' s') if len(samples) > 1 else 'n/a'}.\n")
        w(table(["series", "min", "max", "avg"], rows))
        w("")
        lvl_counts = OrderedDict((k, sum(1 for x in lv if x == k)) for k in (1, 2, 4))
        w("Pressure level samples: " + ", ".join(f"{n} {c}" for n, c in zip(("normal", "warn", "critical"), lvl_counts.values())))

        def delta(k):
            a = samples[0].get("vm", {}).get(k)
            b = samples[-1].get("vm", {}).get(k)
            return (b - a) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
        w("")
        w(table(["counter (first -> last sample)", "delta"], [
            ["swapins", delta("swapins")], ["swapouts", delta("swapouts")],
            ["pageins", delta("pageins")], ["pageouts", delta("pageouts")],
        ]))
        w("")
        w(f"Swap delta (pre-flight -> post-flight): **{fmt(swap_delta, 1, ' MB') if swap_delta is not None else 'n/a'}** "
          f"({fmt(swap_pre, 1)} -> {fmt(swap_post, 1)} MB)")
        w("")
        step = max(1, len(samples) // 30)
        t0 = wall0 / 1e6 if wall0 is not None else samples[0].get("wall", 0)
        w("Timeline (downsampled to <= 30 rows; t on the same clock as the event log, i.e. comparable with "
          "section 5 and 12; negative = before the engine started):\n")
        w(table(["t (s)", "free %", "level", "swap MB", "compressor MB", "nemo RSS MB"],
                [[fmt(s.get("wall", 0) - t0, 1), s.get("mem_free_pct", "n/a"), s.get("pressure_level", "n/a"),
                  fmt(s.get("swap_used_mb"), 0), fmt((s.get("vm", {}).get("compressor_pages") or 0) * pgsz / 1e6, 0),
                  fmt((s.get("nemo_rss_kb") or 0) / 1024, 0)] for s in samples[::step]]))
    else:
        w("No samples (`samples.jsonl` missing or empty): run through `tools/live_diag.sh` to get the timeline.")
        if swap_delta is not None:
            w(f"\nSwap delta (pre-flight -> post-flight): {fmt(swap_delta, 1, ' MB')}")
    w("")

    # ---------------------------------------------------------------- 12. inventory
    w(SECTIONS[12] + "\n")
    inv = []
    for e in errors:
        inv.append(["error", fmt(e.get("t", 0) / 1e6, 3), e.get("msg", ""), json.dumps(e.get("ctx", {}), separators=(",", ":"))])
    for e in warns:
        inv.append(["warn", fmt(e.get("t", 0) / 1e6, 3), e.get("msg", ""), json.dumps(e.get("ctx", {}), separators=(",", ":"))])
    for m in harness.get("warnings", []):
        inv.append(["harness", "", m, ""])
    if status not in ("ok",) and not errors:
        inv.append(["harness", "", f"run status {status} without an error event (crash or killed?)", ""])
    if bad_lines:
        inv.append(["harness", "", f"{bad_lines} unparseable line(s) in events.jsonl (truncated by a crash?)", ""])
    w(f"{len(errors)} error(s), {len(warns)} warning(s) in the event log; {len(harness.get('warnings', []))} harness warning(s).\n")
    if inv:
        w(table(["level", "t (s)", "message", "context"], inv))
    else:
        w("Inventory: empty.")
    if summary.get("error"):
        w(f"\nSummary error: `{summary['error']}`")
    extra = [l for l in (stderr_txt or "").splitlines() if l.strip() and not l.startswith("nemo: ")]
    if extra:
        w("\nOther stderr lines (not engine warn/error mirrors), last 40:\n")
        w("```\n" + "\n".join(extra[-40:]) + "\n```")
    w("")

    # ---------------------------------------------------------------- 13. files
    w(SECTIONS[13] + "\n")
    rows = []
    for n in sorted(os.listdir(run_dir)):
        p = P(n)
        if os.path.isfile(p):
            rows.append([f"`{n}`", human_bytes(os.path.getsize(p))])
    w(table(["file", "size"], rows))
    w("")
    return "\n".join(md)


def main(argv):
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    run_dir = argv[1]
    out = os.path.join(run_dir, "DIAGNOSTIC_SUMMARY.md")
    if "--out" in argv:
        out = argv[argv.index("--out") + 1]
    text = build(run_dir)
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
