#!/usr/bin/env python3
"""End-to-end tests for the nemo CLI, its JSONL event log, and the live diagnostics harness.

SYNTHETIC models only (written by build/diag_synth into the scratch dir); nothing here opens
weights/** or ~/Downloads/**. Python stdlib only.

usage: test_diag.py --nemo BUILD/nemo --scratch DIR [--quick] [--tag NAME]
  --quick   skip the harness + metal + summarizer tests (the sanitizer pass uses this)
"""
import argparse
import array
import glob
import json
import math
import os
import re
import signal
import struct
import subprocess
import sys
import time
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import diag_summary  # noqa: E402  (tools/diag_summary.py: SECTIONS + pct)

G = {"checks": 0, "failed": 0}
ARGS = None


def CHECK(cond, what):
    G["checks"] += 1
    if not cond:
        G["failed"] += 1
        print(f"    CHECK FAILED: {what}", flush=True)
    return bool(cond)


def run(cmd, stdin=None, timeout=300, env=None):
    e = dict(os.environ)
    e.setdefault("ASAN_OPTIONS", "abort_on_error=1:detect_leaks=0")
    e.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
    if env:
        e.update(env)
    p = subprocess.run(cmd, input=stdin, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout, env=e)
    return p.returncode, p.stdout, p.stderr


def last_json(stdout):
    lines = [l for l in stdout.strip().splitlines() if l.strip()]
    return json.loads(lines[-1]) if lines else None


def read_log(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def cpu_model():
    return os.path.join(ARGS.scratch, "cpu")


def metal_model():
    return os.path.join(ARGS.scratch, "metal")


def vision_model():
    return os.path.join(ARGS.scratch, "vision")


def out(name):
    return os.path.join(ARGS.scratch, f"{ARGS.tag}_{name}")


SMALL = ["--ctx", "256", "--arena-mb", "1", "--chunk", "16"]
KNOWN_EVENTS = {"log_open", "init", "phase", "forward", "layer", "kernel", "token", "stats", "warn", "error",
                "summary", "bench", "prefix", "reset", "residency", "arena_warm_save", "load_phase",
                # vision round: one per encoded image (nemo vision, chat --image)
                "vision"}
KERNELS = {"matmul_bf16", "matmul_f32", "matmul_fp8", "matmul_i8", "matmul_group", "gdp_mixer", "dsa_kv_append", "dsa_indexer_k_append",
           "dsa_indexer_topk", "dsa_sparse_mqa", "experts",
           # glue ops (batching round: host code before, backend ops now)
           "wide_read_norm", "wide_write", "rmsnorm", "layer_norm", "ffn_act", "add", "moe_combine",
           # spec-decode round: GPU-side GDP snapshot / restore (Backend::copy)
           "copy",
           # vision round: the image tower's ops
           "rope_pairs", "attention", "silu_mul", "gelu_tanh"}


def check_log_schema(evs, where):
    """Contract checks shared by every run: src/diag/log.hpp."""
    ok = CHECK(len(evs) >= 2, f"{where}: at least log_open + summary")
    if not ok:
        return
    CHECK(evs[0]["ev"] == "log_open" and evs[0].get("schema") == "nemo-diag-v1", f"{where}: first line is log_open v1")
    CHECK(isinstance(evs[0].get("wall_epoch_us"), int), f"{where}: log_open.wall_epoch_us")
    CHECK(evs[-1]["ev"] == "summary", f"{where}: last line is summary")
    ts = [e.get("t") for e in evs]
    CHECK(all(isinstance(t, int) and t >= 0 for t in ts), f"{where}: integer t on every line")
    CHECK(all(a <= b for a, b in zip(ts, ts[1:])), f"{where}: t non-decreasing in file order")
    CHECK(all(e.get("lvl") in ("error", "warn", "info", "debug", "trace") for e in evs), f"{where}: lvl on every line")
    unknown = {e["ev"] for e in evs} - KNOWN_EVENTS
    CHECK(not unknown, f"{where}: only documented event types (unknown: {unknown})")


def check_summary(s, where, status="ok"):
    CHECK(s is not None and s.get("status") == status, f"{where}: summary status {status} (got {s and s.get('status')})")
    if not s:
        return
    for k in ("cmd", "exit_code", "generated_tokens", "arena", "mtp", "peak", "ms_per_token", "warnings", "errors"):
        CHECK(k in s, f"{where}: summary has {k}")
    m = s.get("ms_per_token", {})
    CHECK(m.get("p50", 0) <= m.get("p95", 0) <= m.get("p99", 0) <= m.get("max", 0), f"{where}: ms/token percentiles ordered {m}")
    hr = s.get("arena", {}).get("hit_rate", 0)
    CHECK(0.0 <= hr <= 1.0, f"{where}: arena hit_rate in [0,1] ({hr})")


# =============================================================================== tests
def test_chat_piped():
    log = out("chat.jsonl")
    rc, so, se = run([ARGS.nemo, "chat", "--weights-dir", cpu_model(), "--log-file", log, "--mtp", "off", "--max-tokens", "10",
                      "--echo"] + SMALL, stdin="hello world\n/stats\nsecond turn please\n/quit\n")
    CHECK(rc == 0, f"chat rc 0 (got {rc}; stderr {se[-300:]})")
    s = last_json(so)
    check_summary(s, "chat")
    CHECK(s and s.get("turns") == 2, "chat: 2 turns")
    CHECK(s and s.get("generated_tokens", 0) > 0, "chat: generated tokens > 0")
    lines = so.splitlines()
    i = next((k for k, l in enumerate(lines) if l == "> hello world"), None)
    CHECK(i is not None and i + 1 < len(lines) and lines[i + 1].strip() != "", "chat: tokens printed after the first prompt")
    CHECK("[stats]" in so, "chat: /stats printed")
    evs = read_log(log)
    check_log_schema(evs, "chat log")
    CHECK(sum(1 for e in evs if e["ev"] == "token") >= 1, "chat log: token events")
    CHECK(sum(1 for e in evs if e["ev"] == "phase" and e.get("name") == "turn") == 2, "chat log: 2 turn phases")
    CHECK(any(e["ev"] == "stats" for e in evs), "chat log: stats event from /stats")
    print(f"    chat: {s and s.get('turns')} turns, {s and s.get('generated_tokens')} tokens, {len(evs)} events")


def test_chat_mtp():
    log = out("chat_mtp.jsonl")
    # --mtp auto explicitly: the default is off since live run #1 (ed8a277); this test covers the MTP REPL path.
    rc, so, se = run([ARGS.nemo, "chat", "--weights-dir", cpu_model(), "--log-file", log, "--mtp", "auto", "--max-tokens", "12"] + SMALL,
                     stdin="hello world\n")
    s = last_json(so)
    CHECK(rc == 0, f"chat mtp rc 0 (got {rc}; {se[-300:]})")
    check_summary(s, "chat mtp")
    CHECK(s and s["mtp"]["enabled"] and s["mtp"]["drafted"] > 0, "chat mtp: --mtp auto -> MTP on, drafts made")
    evs = read_log(log)
    phases = {e.get("phase") for e in evs if e["ev"] == "layer"}
    CHECK(not phases, "chat mtp: no layer events at the default info level")
    print(f"    chat (MTP auto): drafted {s and s['mtp']['drafted']}, acceptance {s and s['mtp']['acceptance']:.3f}")


def test_bench_schema():
    log = out("bench.jsonl")
    # --mtp auto explicitly (default off since ed8a277): the schema checks need mtp layer events.
    rc, so, se = run([ARGS.nemo, "bench", "--weights-dir", cpu_model(), "--tokens", "24", "--prompt", "40", "--log-file", log,
                      "--log-level", "debug", "--kernel-events", "on", "--mtp", "auto",
                      "--summary-file", out("bench_summary.json")] + SMALL)
    CHECK(rc == 0, f"bench rc 0 (got {rc}; {se[-300:]})")
    s = last_json(so)
    check_summary(s, "bench")
    with open(out("bench_summary.json")) as f:
        CHECK(json.load(f) == s, "bench: --summary-file == stdout summary")
    CHECK(s["generated_tokens"] >= 24, "bench: generated >= --tokens")
    CHECK("bench: backend cpu" in so and "tok/s" in so, "bench: throughput line printed")
    evs = read_log(log)
    check_log_schema(evs, "bench log")
    CHECK(evs[-1] == {**evs[-1], **{"ev": "summary"}} and evs[-1]["status"] == "ok", "bench log: summary event == ok")
    init = next(e for e in evs if e["ev"] == "init")
    for path in ("backend", "mmap.dense_bytes", "mmap.experts_bytes", "arena.budget_bytes", "arena.slots", "kv.budget_bytes",
                 "kv.capacity_tokens", "gdp_bytes", "schedule.blocks", "schedule.gdp", "schedule.dsa", "schedule.moe", "mtp.enabled"):
        v = init
        for k in path.split("."):
            v = v.get(k) if isinstance(v, dict) else None
        CHECK(v is not None, f"init.{path} present")
    CHECK(init["schedule"]["blocks"] == 40 and init["schedule"]["dsa"] == 8, "init schedule 40 blocks / 8 DSA")
    layers = [e for e in evs if e["ev"] == "layer"]
    kinds = {e["kind"] for e in layers}
    CHECK({"gdp", "dsa", "moe", "dense", "readout", "mtp"} <= kinds, f"layer kinds complete ({kinds})")
    CHECK(all(isinstance(e["us"], int) and e["us"] >= 0 and isinstance(e["id"], int) for e in layers), "layer us/id ints")
    moe = [e for e in layers if e["kind"] == "moe"]
    wave_keys = ("union", "calls", "miss", "waves", "route_us", "io_us")
    CHECK(moe and all(all(k in e for k in wave_keys) and e["calls"] >= e["union"] >= 1 and e["waves"] >= 1 and
                      e["route_us"] + e["io_us"] <= e["us"] + 1 for e in moe),
          "moe layer events carry union/calls/miss/waves/route_us/io_us (calls >= union, waits within the layer)")
    CHECK(not any("union" in e for e in layers if e["kind"] != "moe"), "wave fields only on moe layer events")
    gdp_ids = {e["id"] for e in layers if e["kind"] == "gdp"}
    dsa_ids = {e["id"] for e in layers if e["kind"] == "dsa"}
    CHECK(len(gdp_ids) == 32 and dsa_ids == {5, 12, 21, 30, 39, 48, 57, 64}, "layer ids: 32 GDP, DSA @5..64")
    kern = [e for e in evs if e["ev"] == "kernel"]
    CHECK(len(kern) > 0 and {e["name"] for e in kern} <= KERNELS, "kernel events with known names")
    CHECK(all(e.get("clock") == "host" for e in kern), "cpu kernel events: host clock")
    # dense projections: matmul_i8 under the CLI default --dense int8 (REPORT-dense-quant.md), matmul_bf16 with --dense bf16
    CHECK({"gdp_mixer", "dsa_sparse_mqa", "experts"} <= {e["name"] for e in kern} and
          bool({"matmul_bf16", "matmul_i8"} & {e["name"] for e in kern}), "core kernels seen")
    CHECK(all(e["kind"] in ("gdp", "dsa", "moe", "dense", "readout", "mtp") for e in kern), "kernel events carry a layer context")
    toks = [e for e in evs if e["ev"] == "token"]
    CHECK([t["step"] for t in toks] == list(range(1, len(toks) + 1)), "token steps 1..N")
    need = ("pos", "emitted", "ids", "us", "us_per_tok", "arena", "hits_total", "misses_total", "mtp", "kv_bytes", "gdp_bytes", "rss")
    CHECK(all(all(k in t for k in need) for t in toks), "token events carry every documented field")
    CHECK(all(len(t["ids"]) == t["emitted"] for t in toks), "token ids length == emitted")
    CHECK(sum(t["emitted"] for t in toks) + 1 == s["generated_tokens"], "sum(emitted) + first token == generated")
    CHECK(all(b["kv_bytes"] >= a["kv_bytes"] for a, b in zip(toks, toks[1:])), "kv_bytes non-decreasing")
    pre = next(e for e in evs if e["ev"] == "phase" and e["name"] == "prefill")
    CHECK(pre["arena"]["hits"] + sum(t["arena"]["hits"] for t in toks) == s["arena"]["hits"], "arena hit deltas add up")
    CHECK(pre["arena"]["misses"] + sum(t["arena"]["misses"] for t in toks) == s["arena"]["misses"], "arena miss deltas add up")
    CHECK(sum(t["mtp"]["drafted"] for t in toks) == s["mtp"]["drafted"], "MTP drafted deltas add up")
    CHECK(sum(t["mtp"]["accepted"] for t in toks) == s["mtp"]["accepted"], "MTP accepted deltas add up")
    CHECK(s["peak"]["kv_bytes"] == max(t["kv_bytes"] for t in toks), "peak kv == max token kv")
    fw = [e for e in evs if e["ev"] == "forward"]
    CHECK(fw and all(e["phase"] in ("prefill", "verify", "commit", "decode") for e in fw), "forward phases")
    CHECK(sum(e["n"] for e in fw if e["phase"] == "prefill") == 40, "prefill forwards cover the 40-token prompt")
    print(f"    bench: {len(evs)} events ({len(layers)} layer, {len(kern)} kernel, {len(toks)} token), "
          f"{s['decode_tok_s']:.1f} tok/s, arena hit {100 * s['arena']['hit_rate']:.1f}%")


def test_bench_levels():
    log = out("bench_info.jsonl")
    rc, so, _ = run([ARGS.nemo, "bench", "--weights-dir", cpu_model(), "--tokens", "6", "--prompt", "12", "--mtp", "off",
                     "--log-file", log] + SMALL)
    evs = read_log(log)
    CHECK(rc == 0, "bench info rc 0")
    CHECK(not any(e["ev"] in ("layer", "kernel", "forward") for e in evs), "info level: no debug events")
    CHECK(sum(e["ev"] == "token" for e in evs) == 5, "info level: token events kept (6 tokens = 1 + 5 steps)")
    log2 = out("bench_auto.jsonl")
    rc, so, _ = run([ARGS.nemo, "bench", "--weights-dir", cpu_model(), "--tokens", "4", "--prompt", "12", "--mtp", "off",
                     "--log-file", log2, "--log-level", "debug"] + SMALL)
    evs = read_log(log2)
    CHECK(rc == 0 and any(e["ev"] == "layer" for e in evs), "debug level: layer events")
    CHECK(not any(e["ev"] == "kernel" for e in evs), "kernel-events auto on cpu: none")
    CHECK(last_json(so)["mtp"]["enabled"] is False, "--mtp off honoured")


def test_prefetch_vote_cli():
    """perf-prefetch-mtp round: --prefetch-vote / --prefetch-top-b / --prefetch-vote-min-n /
    --prefetch-first-moe / --mtp-append reach the engine (init event), change no generated token
    (IO scheduling / bitwise-equal MTP rows), the debug layer events carry the vote histograms,
    and tools/prefetch_vote_replay.py reproduces the engine's own selection from them."""
    replay = os.path.join(ROOT, "tools", "prefetch_vote_replay.py")
    common = ["--tokens", "10", "--prompt", "48", "--mtp", "auto", "--log-level", "debug", "--no-arena-warm"] + SMALL
    logs, ids = {}, {}
    variants = {
        "base": [],
        "vote": ["--prefetch-vote", "2", "--prefetch-vote-min-n", "8", "--mtp-append", "kv"],
        "all": ["--prefetch-vote", "2", "--prefetch-top-b", "6", "--prefetch-vote-min-n", "8", "--prefetch-first-moe", "on",
                "--mtp-append", "kv", "--io-threads", "3"],
    }
    for name, extra in variants.items():
        logs[name] = out(f"pfvote_{name}.jsonl")
        rc, so, se = run([ARGS.nemo, "bench", "--weights-dir", cpu_model(), "--log-file", logs[name]] + common + extra)
        CHECK(rc == 0, f"prefetch vote bench {name}: rc 0 (got {rc}; {se[-300:]})")
        evs = read_log(logs[name])
        ids[name] = [i for e in evs if e["ev"] == "token" for i in e["ids"]]
        init = next(e for e in evs if e["ev"] == "init")
        if name == "all":
            a = init["arena"]
            CHECK(a.get("prefetch_vote") == 2 and a.get("prefetch_top_b") == 6 and a.get("prefetch_vote_min_n") == 8 and
                  a.get("prefetch_first_moe") is True and init["mtp"].get("append") == "kv", "init: prefetch vote knobs + mtp.append")
        if name == "base":
            a = init["arena"]
            CHECK(a.get("prefetch_vote") == 0 and a.get("prefetch_top_b") == 0 and a.get("prefetch_vote_min_n") == 16 and
                  a.get("prefetch_first_moe") is False and init["mtp"].get("append") == "full", "init: defaults = old behaviour")
    CHECK(ids["base"] and ids["vote"] == ids["base"] and ids["all"] == ids["base"],
          "generated ids identical with vote / top-B / first-MoE / mtp-append kv")
    # histograms: consistent, identical across runs (router logits are), selection == replay
    def moe_events(name):
        fw = {}
        for e in read_log(logs[name]):
            if e["ev"] == "layer" and e["kind"] == "moe" and e["n"] >= 8:
                fw.setdefault(e["fwd"], []).append(e)
        return [r for rows in fw.values() for r in rows if r["blk"] != min(x["blk"] for x in rows)]
    mv, mb = moe_events("vote"), moe_events("base")
    CHECK(mv and all(len(e["vote_all"]) == 16 and sum(e["vote_all"]) == e["cand"] and sum(e["vote_hit"]) == e["cand_hit"] and
                     e["pred"] <= e["cand"] and e["pred_hit"] <= e["cand_hit"] for e in mv), "moe events: vote histograms consistent")
    CHECK([e["vote_all"] for e in mv] == [e["vote_all"] for e in mb], "vote histograms identical with and without the filter")
    CHECK(all(e["pred"] == e["cand"] for e in mb), "union run: pred == cand")
    rc, so, se = run([sys.executable, "-I", replay, logs["vote"], "--min-n", "8", "--votes", "1,2,3", "--top-b", "6", "--json"])
    CHECK(rc == 0, f"replay rc 0 ({se[-300:]})")
    rep = json.loads(so)
    rows = {(r["vote"], r["top_b"]): r for r in rep["lookahead"]}
    CHECK(rows[(1, 0)]["kept"] == sum(e["cand"] for e in mv) and rows[(1, 0)]["hit"] == sum(e["cand_hit"] for e in mv),
          "replay vote 1 == the union candidates")
    CHECK(rows[(2, 0)]["kept"] == sum(e["pred"] for e in mv) and rows[(2, 0)]["hit"] == sum(e["pred_hit"] for e in mv),
          "replay vote 2 == the engine's vote-2 prefetch (kept + hits)")
    CHECK(rows[(3, 0)]["kept"] <= rows[(2, 0)]["kept"] <= rows[(1, 0)]["kept"], "replay: kept non-increasing in the threshold")
    fa = [e for e in read_log(logs["all"]) if e["ev"] == "layer" and e["kind"] == "moe" and e["n"] >= 8]
    CHECK(any(e["blk"] == min(x["blk"] for x in fa) and e.get("cand", 0) > 0 for e in fa), "first-MoE: cross-chunk candidates logged")
    rc, so, _ = run([sys.executable, "-I", replay, logs["all"], "--min-n", "8"])
    CHECK(rc == 0 and "first MoE layer" in so and "lookahead" in so, "replay text report (lookahead + first MoE)")
    # flag validation
    for bad in (["--prefetch-vote", "-1"], ["--prefetch-top-b", "-2"], ["--prefetch-vote-min-n", "0"], ["--mtp-append", "fast"],
                ["--prefetch-first-moe", "yes"]):
        rc, so, se = run([ARGS.nemo, "bench", "--weights-dir", cpu_model(), "--log-file", out("pfvote_bad.jsonl")] + bad)
        CHECK(rc != 0, f"{' '.join(bad)} rejected")
    print(f"    prefetch vote CLI: ids identical ({len(ids['base'])} tokens) x3; replay vote 1/2/3 kept "
          f"{rows[(1, 0)]['kept']:.0f}/{rows[(2, 0)]['kept']:.0f}/{rows[(3, 0)]['kept']:.0f} of the lookahead candidates, "
          f"hits {rows[(1, 0)]['hit']:.0f}/{rows[(2, 0)]['hit']:.0f}/{rows[(3, 0)]['hit']:.0f}")


def test_prefetch_budget_cli():
    """perf2-prefetch-budget round: --prefetch-budget / --demote-unused-prefetch on|off reach the engine (init event),
    change no generated token (IO scheduling only), the summary counts dropped targets, --spec auto honours an
    explicit demote off, debug layer events carry vote_res / vote_res_hit, and prefetch_vote_replay.py --budget
    replays reads consistently with the histograms."""
    replay = os.path.join(ROOT, "tools", "prefetch_vote_replay.py")
    common = ["--tokens", "10", "--prompt", "48", "--log-level", "debug", "--no-arena-warm"] + SMALL
    variants = {
        "base": ["--mtp", "off"],
        "b3": ["--mtp", "off", "--prefetch-budget", "3", "--prefetch-vote-min-n", "8"],
        "b2v": ["--mtp", "off", "--prefetch-budget", "2", "--prefetch-vote", "2", "--prefetch-top-b", "6",
                "--prefetch-vote-min-n", "8", "--prefetch-first-moe", "on", "--prefetch-depth", "2", "--io-threads", "3",
                "--demote-unused-prefetch", "off"],
        "auto": ["--spec", "auto"],
        "auto_off": ["--spec", "auto", "--demote-unused-prefetch", "off", "--prefetch-budget", "4", "--prefetch-vote-min-n", "8"],
    }
    logs, ids, inits, sums = {}, {}, {}, {}
    for name, extra in variants.items():
        logs[name] = out(f"pfbudget_{name}.jsonl")
        rc, so, se = run([ARGS.nemo, "bench", "--weights-dir", cpu_model(), "--log-file", logs[name]] + common + extra)
        CHECK(rc == 0, f"prefetch budget bench {name}: rc 0 (got {rc}; {se[-300:]})")
        evs = read_log(logs[name])
        ids[name] = [i for e in evs if e["ev"] == "token" for i in e["ids"]]
        inits[name] = next(e for e in evs if e["ev"] == "init")["arena"]
        sums[name] = last_json(so) or {}
    CHECK(ids["base"] and ids["b3"] == ids["base"] and ids["b2v"] == ids["base"], "generated ids identical with a read budget")
    CHECK(ids["auto"] and ids["auto_off"] == ids["auto"], "--spec auto: ids identical with budget + demote off")
    CHECK(inits["base"].get("prefetch_budget") == 0 and inits["base"].get("demote_unused_prefetch") is True,
          "init: budget 0 + demote on by default")
    CHECK(inits["b3"].get("prefetch_budget") == 3 and inits["b2v"].get("demote_unused_prefetch") is False,
          "init: budget + demote off reach the engine")
    CHECK(inits["auto"].get("demote_unused_prefetch") is True and inits["auto_off"].get("demote_unused_prefetch") is False,
          "--spec auto: demote on by default, an explicit off is honoured")
    ab, a3 = sums["base"].get("arena", {}), sums["b3"].get("arena", {})
    CHECK(ab.get("prefetch_over_budget") == 0 and a3.get("prefetch_over_budget", 0) > 0,
          f"summary: prefetch_over_budget 0 vs {a3.get('prefetch_over_budget')}")
    # debug histograms with residency; identical candidates across runs
    def moe_events(name):
        fw = {}
        for e in read_log(logs[name]):
            if e["ev"] == "layer" and e["kind"] == "moe" and e["n"] >= 8:
                fw.setdefault(e["fwd"], []).append(e)
        return [r for rows in fw.values() for r in rows if r["blk"] != min(x["blk"] for x in rows)]
    mb, m3 = moe_events("base"), moe_events("b3")
    CHECK(mb and all(len(e["vote_res"]) == 16 and len(e["vote_res_hit"]) == 16 and
                     all(r <= a for r, a in zip(e["vote_res"], e["vote_all"])) and
                     all(r <= h for r, h in zip(e["vote_res_hit"], e["vote_hit"])) for e in mb),
          "moe events: vote_res / vote_res_hit consistent")
    CHECK([e["vote_all"] for e in m3] == [e["vote_all"] for e in mb], "vote histograms identical with a budget")
    rc, so, se = run([sys.executable, "-I", replay, logs["base"], "--min-n", "8", "--votes", "1,2", "--top-b", "6",
                      "--budget", "2,4,512", "--json"])
    CHECK(rc == 0, f"replay --budget rc 0 ({se[-300:]})")
    rep = json.loads(so)
    rows = {(r["vote"], r["top_b"], r["budget"]): r for r in rep["lookahead"]}
    reads1 = sum(sum(e["vote_all"]) - sum(e["vote_res"]) for e in mb)
    CHECK(rep["residency"] is True and rows[(1, 0, 0)]["reads"] == reads1, f"replay: union reads == candidates - resident ({reads1})")
    calls = rep["layer_calls"]
    CHECK(abs(rows[(1, 0, 512)]["reads"] - reads1) < 1e-6 and abs(rows[(1, 0, 512)]["kept"] - rows[(1, 0, 0)]["kept"]) < 1e-6,
          "replay: budget 512 == the union")
    CHECK(rows[(1, 0, 2)]["reads"] <= 2 * calls + 1e-6 and rows[(1, 0, 2)]["reads"] <= rows[(1, 0, 4)]["reads"] <= reads1 + 1e-6,
          "replay: reads <= budget x calls, monotone in the budget")
    CHECK(rows[(2, 0, 4)]["reads"] <= rows[(2, 0, 0)]["reads"] + 1e-6, "replay: a budget never adds reads to a vote row")
    rc, so, _ = run([sys.executable, "-I", replay, logs["base"], "--min-n", "8", "--budget", "4"])
    CHECK(rc == 0 and "budget" in so and "reads" in so, "replay text report with --budget")
    # old logs without vote_res: --budget rows are skipped, read columns null, rc 0
    old = out("pfbudget_old.jsonl")
    with open(logs["base"], encoding="utf-8") as fi, open(old, "w", encoding="utf-8") as fo:
        for line in fi:
            e = json.loads(line)
            e.pop("vote_res", None)
            e.pop("vote_res_hit", None)
            fo.write(json.dumps(e) + "\n")
    rc, so, _ = run([sys.executable, "-I", replay, old, "--min-n", "8", "--budget", "4", "--json"])
    r_old = json.loads(so) if rc == 0 else {}
    CHECK(rc == 0 and r_old.get("residency") is False and all(r["budget"] == 0 and r["reads"] is None for r in r_old["lookahead"]),
          "replay: logs without residency skip --budget")
    for bad in (["--prefetch-budget", "513"], ["--prefetch-budget", "-1"], ["--demote-unused-prefetch", "maybe"]):
        rc, so, se = run([ARGS.nemo, "bench", "--weights-dir", cpu_model(), "--log-file", out("pfbudget_bad.jsonl")] + bad)
        CHECK(rc != 0, f"{' '.join(bad)} rejected")
    print(f"    prefetch budget CLI: ids identical ({len(ids['base'])} tokens) x3 + auto x2; over-budget drops "
          f"{a3.get('prefetch_over_budget')}; replay union reads {reads1}, budget 2/4 -> "
          f"{rows[(1, 0, 2)]['reads']:.0f}/{rows[(1, 0, 4)]['reads']:.0f} over {calls} layer calls")

def test_errors():
    # a. weights dir missing
    log = out("err_dir.jsonl")
    rc, so, se = run([ARGS.nemo, "bench", "--weights-dir", "/nonexistent/nemo-weights", "--log-file", log])
    s = last_json(so)
    CHECK(rc == 1, f"missing dir: rc 1 (got {rc})")
    check_summary(s, "missing dir", status="error")
    CHECK("does not exist" in s.get("error", ""), "missing dir: error message in summary")
    evs = read_log(log)
    check_log_schema(evs, "missing dir log")
    CHECK(any(e["ev"] == "error" and "does not exist" in e["msg"] for e in evs), "missing dir: error event")
    CHECK("nemo: error:" in se, "missing dir: error mirrored to stderr")
    # b. usage error (log flags honoured)
    log = out("err_usage.jsonl")
    rc, so, se = run([ARGS.nemo, "bench", "--weights-dir", cpu_model(), "--bogus-flag", "--log-file", log])
    s = last_json(so)
    CHECK(rc == 2 and s["status"] == "usage_error" and "--bogus-flag" in s["error"], "usage error: rc 2 + summary")
    CHECK(any(e["ev"] == "error" for e in read_log(log)), "usage error: logged")
    rc, so, _ = run([ARGS.nemo])
    CHECK(rc == 2 and last_json(so)["status"] == "usage_error", "no command: usage_error summary")
    # c. not a weights dir (no manifest)
    empty = out("empty_dir")
    os.makedirs(empty, exist_ok=True)
    rc, so, _ = run([ARGS.nemo, "chat", "--weights-dir", empty], stdin="hi\n")
    s = last_json(so)
    CHECK(rc == 1 and s["status"] == "error" and s.get("error"), f"empty dir: error summary ({s and s.get('error')})")
    # d. mid-run failure: capacity exhausted after some tokens
    log = out("err_ctx.jsonl")
    rc, so, se = run([ARGS.nemo, "bench", "--weights-dir", cpu_model(), "--ctx", "48", "--prompt", "40", "--tokens", "32",
                      "--arena-mb", "1", "--log-file", log, "--log-level", "debug"])
    s = last_json(so)
    CHECK(rc == 1, f"capacity: rc 1 (got {rc})")
    check_summary(s, "capacity", status="error")
    CHECK("capacity" in s.get("error", ""), "capacity: message")
    CHECK(s.get("generated_tokens", 0) > 1, "capacity: partial progress kept in the summary")
    evs = read_log(log)
    check_log_schema(evs, "capacity log")
    err = [e for e in evs if e["ev"] == "error"]
    CHECK(len(err) == 1 and err[0]["ctx"].get("phase") in ("verify", "decode", "draft", "commit"), "capacity: error ctx.phase")
    CHECK(any(e["ev"] == "warn" and "--ctx" in e["msg"] for e in evs), "capacity: pre-run budget warning")
    # e. I/O failure INSIDE a layer: a copy of the synthetic model whose manifest points layer
    #    21's expert spans past the end of experts.bin (WeightStore does not validate
    #    expert_ranges) -> the arena read fails in MoE layer 21; the error context must name
    #    that layer (not -1 / none).
    trunc = out("badspan_model")
    os.makedirs(trunc, exist_ok=True)
    for f in os.listdir(cpu_model()):
        with open(os.path.join(cpu_model(), f), "rb") as src:
            data = src.read()
        if f == "manifest.json":
            m = json.loads(data)
            for r in m["expert_ranges"]["21"].values():
                r["off"] += 1 << 30
            data = json.dumps(m).encode()
        with open(os.path.join(trunc, f), "wb") as dst:
            dst.write(data)
    log = out("err_io.jsonl")
    rc, so, se = run([ARGS.nemo, "bench", "--weights-dir", trunc, "--tokens", "4", "--prompt", "8", "--io-threads", "0",
                      "--log-file", log] + SMALL)
    s2 = last_json(so)
    CHECK(rc == 1 and "arena fetch failed" in s2.get("error", ""), f"bad span: arena error ({s2.get('error')})")
    err = [e for e in read_log(log) if e["ev"] == "error"]
    CHECK(err and err[0]["ctx"].get("layer_kind") == "moe" and err[0]["ctx"].get("layer", -1) >= 0,
          f"bad span: error ctx names the MoE layer ({err and err[0]['ctx']})")
    CHECK(err and err[0]["ctx"].get("layer") == 21, "bad span: failing layer is 21")
    print(f"    errors: missing-dir / usage / empty-dir / capacity-after-{s.get('generated_tokens')}-tokens / "
          f"in-layer IO error @{err and err[0]['ctx'].get('layer_kind')}:{err and err[0]['ctx'].get('layer')} all summarised")


def test_signals():
    # SIGINT -> graceful stop, status interrupted, exit 130
    log = out("sigint.jsonl")
    p = subprocess.Popen([ARGS.nemo, "bench", "--weights-dir", cpu_model(), "--tokens", "100000", "--prompt", "16",
                          "--ctx", "200000", "--arena-mb", "1", "--log-file", log], stdout=subprocess.PIPE, text=True,
                         encoding="utf-8", errors="replace")
    time.sleep(1.0)
    p.send_signal(signal.SIGINT)
    so, _ = p.communicate(timeout=60)
    s = last_json(so)
    CHECK(p.returncode == 130 and s and s["status"] == "interrupted", f"SIGINT: rc 130 + interrupted (rc {p.returncode})")
    CHECK(read_log(log)[-1]["ev"] == "summary", "SIGINT: log closed by summary")
    # SIGINT during a long prefill: interrupted at the next forward boundary, not after it
    log = out("sigint_prefill.jsonl")
    p = subprocess.Popen([ARGS.nemo, "bench", "--weights-dir", cpu_model(), "--tokens", "4", "--prompt", "150000",
                          "--ctx", "160000", "--chunk", "16", "--arena-mb", "1", "--log-file", log],
                         stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    time.sleep(1.0)
    t0 = time.time()
    p.send_signal(signal.SIGINT)
    so, _ = p.communicate(timeout=60)
    s = last_json(so)
    evs = read_log(log)
    w = [e for e in evs if e["ev"] == "warn" and "interrupted" in e["msg"]]
    CHECK(p.returncode == 130 and s and s["status"] == "interrupted", f"SIGINT in prefill: rc 130 + interrupted (rc {p.returncode})")
    CHECK(w and w[0]["ctx"].get("phase") == "prefill", "SIGINT in prefill: phase prefill recorded")
    CHECK(time.time() - t0 < 5.0, "SIGINT in prefill: stopped promptly")
    CHECK(evs[-1]["ev"] == "summary", "SIGINT in prefill: log closed by summary")
    # SIGSEGV -> crash record (stdout JSON + error line in the log), process dies by the signal
    log = out("crash.jsonl")
    p = subprocess.Popen([ARGS.nemo, "bench", "--weights-dir", cpu_model(), "--tokens", "100000", "--prompt", "16",
                          "--ctx", "200000", "--arena-mb", "1", "--log-file", log], stdout=subprocess.PIPE, text=True,
                         encoding="utf-8", errors="replace")
    time.sleep(1.0)
    p.send_signal(signal.SIGSEGV)
    so, _ = p.communicate(timeout=60)
    s = last_json(so)
    CHECK(p.returncode == -signal.SIGSEGV, f"SIGSEGV: died by the signal (rc {p.returncode})")
    CHECK(s and s["status"] == "crash" and s["signal"] == signal.SIGSEGV, "SIGSEGV: crash summary on stdout")
    with open(log) as f:
        lines = [l for l in f.read().splitlines() if l.strip()]
    last = json.loads(lines[-1])
    CHECK(last["ev"] == "error" and "fatal signal" in last["msg"], "SIGSEGV: error line closes the log")
    # the summarizer copes with a crashed log
    rd = out("crash_run")
    os.makedirs(rd, exist_ok=True)
    os.replace(log, os.path.join(rd, "events.jsonl"))
    with open(os.path.join(rd, "stdout.txt"), "w") as f:
        f.write(so)
    rc, _, se = run([sys.executable, "-I", os.path.join(ROOT, "tools", "diag_summary.py"), rd])
    md = open(os.path.join(rd, "DIAGNOSTIC_SUMMARY.md")).read()
    CHECK(rc == 0 and "fatal signal" in md and "**crash**" in md, "crash log -> summary with the crash inventoried")


# ------------------------------------------------------------------------- summary parsing
def section(md, heading):
    i = md.find(heading)
    if i < 0:
        return ""
    j = md.find("\n## ", i + len(heading))
    return md[i:] if j < 0 else md[i:j]


def tables(text):
    """All markdown tables in text -> list of (headers, rows)."""
    out_, cur = [], None
    for line in text.splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
            if cur is None:
                cur = (cells, [])
            elif set(line.replace("|", "").strip()) <= {"-"}:
                continue
            else:
                cur[1].append(cells)
        elif cur is not None:
            out_.append(cur)
            cur = None
    if cur is not None:
        out_.append(cur)
    return out_


def num(x):
    m = re.match(r"^-?[0-9.]+", x.replace(",", ""))
    return float(m.group(0)) if m else None


def check_percentile_tables(md, heading):
    n = 0
    for hdr, rows in tables(section(md, heading)):
        hdr = [h[:-3] if h.endswith(" ms") else h for h in hdr]
        if not {"p50", "p95", "p99", "max"} <= set(hdr):
            continue
        ix = [hdr.index(k) for k in ("p50", "p95", "p99", "max")]
        for r in rows:
            v = [num(r[i]) for i in ix]
            if None in v:
                continue
            n += 1
            CHECK(v[0] <= v[1] <= v[2] <= v[3], f"{heading}: percentiles ordered in row {r}")
    return n


def check_summary_md(md, where, expect_tokens=True):
    for h in diag_summary.SECTIONS:
        CHECK(h in md, f"{where}: section '{h}' present")
    if expect_tokens:
        n6 = check_percentile_tables(md, "## 6. Latency percentiles per layer")
        n7 = check_percentile_tables(md, "## 7. Latency percentiles per kernel")
        n4 = check_percentile_tables(md, "## 4. Throughput and per-token latency")
        CHECK(n6 > 5 and n4 >= 1, f"{where}: layer/step percentile rows present ({n6}, {n4})")
        top = [t for t in tables(section(md, "## 5. Top-10 slowest steps")) if "step ms" in t[0]]
        CHECK(top and 1 <= len(top[0][1]) <= 10, f"{where}: top-10 table has 1..10 rows")
        if top:
            i = top[0][0].index("step ms")
            v = [num(r[i]) for r in top[0][1]]
            CHECK(v == sorted(v, reverse=True), f"{where}: top-10 sorted by raw step ms desc")
        ar = section(md, "## 8. Expert arena")
        m = re.search(r"hit-rate over the run \(prefill \+ decode\) \| ([0-9.]+)%", ar)
        CHECK(m and 0.0 <= float(m.group(1)) <= 100.0, f"{where}: arena hit-rate within 0..100% ({m and m.group(1)})")
        for q in re.findall(r"\| \d \| \d+ \| ([0-9.]+)% \|", ar):
            CHECK(0.0 <= float(q) <= 100.0, f"{where}: quarter hit-rate <= 100%")
        pk = section(md, "## 10. Peak memory from logs")
        CHECK(re.search(r"KV \+ indexer.*\| [0-9.]+ (KB|MB|GB)", pk), f"{where}: peak KV reported")
        CHECK(re.search(r"expert arena in use \| [0-9.]+ (KB|MB|GB)", pk), f"{where}: peak arena reported")
        return n7
    return 0


def find_run_dir(stderr):
    m = re.search(r"report -> (\S+)/DIAGNOSTIC_SUMMARY\.md", stderr)
    return m.group(1) if m else None


def test_harness_bench():
    logs = out("logs")
    rc, so, se = run(["bash", os.path.join(ROOT, "tools", "live_diag.sh"), "--weights-dir", cpu_model(), "--backend", "cpu",
                      "--interval", "1", "--tokens", "48", "--prompt", "48", "--out", logs, "--nemo", ARGS.nemo, "--no-build",
                      "--", "--kernel-events", "on"] + SMALL, timeout=600)
    CHECK(rc == 0, f"harness bench rc 0 (got {rc}; {se[-500:]})")
    rd = find_run_dir(se)
    CHECK(rd and os.path.isdir(rd), "harness: run dir reported")
    if not rd:
        return
    CHECK(re.match(r"\d{8}-\d{6}", os.path.basename(rd)), "harness: logs/<timestamp>/ naming")
    for f in ("preflight.txt", "preflight.json", "postflight.json", "events.jsonl", "stdout.txt", "stderr.txt",
              "summary.json", "samples.jsonl", "harness.json", "DIAGNOSTIC_SUMMARY.md"):
        CHECK(os.path.isfile(os.path.join(rd, f)), f"harness: {f} written")
    pre = json.load(open(os.path.join(rd, "preflight.json")))
    CHECK(isinstance(pre.get("processes"), list) and len(pre["processes"]) > 0, "preflight: process list")
    CHECK(isinstance(pre.get("mem_free_pct"), (int, float)) and 0 <= pre["mem_free_pct"] <= 100, "preflight: memory free %")
    CHECK(isinstance(pre.get("swap", {}).get("used_mb"), (int, float)), "preflight: swap used")
    CHECK(isinstance(pre.get("disk", {}).get("avail_gb"), (int, float)), "preflight: df of the weights dir")
    samples = [json.loads(l) for l in open(os.path.join(rd, "samples.jsonl")) if l.strip()]
    CHECK(len(samples) >= 1 and all("vm" in s and "mem_free_pct" in s for s in samples), f"samples: {len(samples)} parsed")
    h = json.load(open(os.path.join(rd, "harness.json")))
    CHECK(h["exit_code"] == 0 and isinstance(h["warnings"], list), "harness.json: exit 0 + warnings list")
    md = open(os.path.join(rd, "DIAGNOSTIC_SUMMARY.md")).read()
    n7 = check_summary_md(md, "harness bench")
    CHECK(n7 > 3, f"harness bench: kernel percentile rows ({n7})")
    CHECK("| status | ok |" in md, "harness bench: verdict ok")
    m = re.search(r"\| memory free % \| (\d+) \| (\d+) \| ([0-9.]+) \|", md)
    CHECK(m and 0 <= int(m.group(1)) <= float(m.group(3)) <= int(m.group(2)) <= 100, "timeline: free% min <= avg <= max")
    CHECK("Swap delta (pre-flight -> post-flight)" in md, "timeline: swap delta")
    sec2 = section(md, "## 2. Pre-flight contamination")
    CHECK("CONTAMINATED" in sec2 or "Contamination list: **none**" in sec2, "pre-flight: contamination verdict")
    flagged = [p for p in pre["processes"] if p.get("flagged")]
    CHECK(all(str(p["pid"]) in sec2 for p in flagged), "pre-flight: every flagged process listed")
    print(f"    harness bench: {rd} ({len(samples)} samples, {len(flagged)} flagged process(es) on this host)")


def test_harness_chat_and_error():
    logs = out("logs")
    rc, so, se = run(["bash", os.path.join(ROOT, "tools", "live_diag.sh"), "--mode", "chat", "--weights-dir", cpu_model(),
                      "--backend", "cpu", "--interval", "1", "--chat-prompt", "hello world", "--out", logs, "--nemo", ARGS.nemo,
                      "--no-build", "--", "--max-tokens", "8"] + SMALL, timeout=600)
    rd = find_run_dir(se)
    CHECK(rc == 0 and rd, f"harness chat rc 0 (got {rc})")
    if rd:
        CHECK("[stats]" in open(os.path.join(rd, "stdout.txt"), errors="replace").read(), "harness chat: piped prompt + /stats ran")
        check_summary_md(open(os.path.join(rd, "DIAGNOSTIC_SUMMARY.md")).read(), "harness chat")
    rc, so, se = run(["bash", os.path.join(ROOT, "tools", "live_diag.sh"), "--weights-dir", "/nonexistent/w", "--backend", "cpu",
                      "--interval", "1", "--out", logs, "--nemo", ARGS.nemo, "--no-build"], timeout=600)
    rd = find_run_dir(se)
    CHECK(rc == 1 and rd, f"harness error: engine rc propagated (got {rc})")
    if rd:
        md = open(os.path.join(rd, "DIAGNOSTIC_SUMMARY.md")).read()
        check_summary_md(md, "harness error", expect_tokens=False)
        inv = section(md, "## 12. Warn / error inventory")
        CHECK("does not exist" in inv and "| error |" in inv, "harness error: error inventoried in section 12")
        CHECK("engine exited with code 1" in inv, "harness error: harness warning inventoried")
        CHECK("run status **error**" in md, "harness error: verdict flags the error")


def test_harness_killed():
    logs = out("logs_killed")
    h = subprocess.Popen(["bash", os.path.join(ROOT, "tools", "live_diag.sh"), "--weights-dir", cpu_model(), "--backend", "cpu",
                          "--interval", "1", "--tokens", "100000", "--prompt", "16", "--out", logs, "--nemo", ARGS.nemo,
                          "--no-build", "--", "--ctx", "200000", "--arena-mb", "1"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    samples = None
    for _ in range(100):
        time.sleep(0.2)
        got = glob.glob(os.path.join(logs, "*", "samples.jsonl"))
        if got and os.path.getsize(got[0]) > 0:
            samples = got[0]
            break
    CHECK(samples is not None, "killed harness: sampler started")
    h.kill()                                    # SIGKILL: no trap can run
    h.wait()
    rd = os.path.dirname(samples) if samples else ""
    # "--": the pattern starts with "--", which BSD pkill otherwise rejects as an option
    # ("illegal option -- -") -- the engine then kept running (--tokens 100000, ~85% CPU)
    # as an orphan after every test run.
    subprocess.run(["pkill", "-f", "--", f"--log-file {rd}/events.jsonl"], capture_output=True)   # the engine (own process)
    time.sleep(2.5)                             # > interval: an orphaned sampler would append again
    n0 = os.path.getsize(samples) if samples else 0
    time.sleep(2.5)
    CHECK(samples and os.path.getsize(samples) == n0, "killed harness: the sampler exits instead of being orphaned")


def test_metal():
    log = out("metal.jsonl")
    rc, so, se = run([ARGS.nemo, "bench", "--backend", "metal", "--weights-dir", metal_model(), "--tokens", "12", "--prompt", "24",
                      "--ctx", "256", "--arena-mb", "1", "--chunk", "8", "--log-file", log, "--log-level", "debug"], timeout=600)
    s = last_json(so)
    if s and s.get("status") == "error" and "Metal" in s.get("error", "") and "device" in s.get("error", ""):
        print(f"    SKIP: no Metal device ({s['error']})")
        return
    CHECK(rc == 0, f"metal bench rc 0 (got {rc}; {(s or {}).get('error')}; {se[-300:]})")
    check_summary(s, "metal")
    evs = read_log(log)
    check_log_schema(evs, "metal log")
    init = next(e for e in evs if e["ev"] == "init")
    CHECK(init["backend"] == "metal" and init["kernel_events"] is True, "metal: backend metal, kernel events auto-on")
    kern = [e for e in evs if e["ev"] == "kernel"]
    names = {e["name"] for e in kern}
    # (dense-wide round: on Metal wide_write / ffn_act / add run fused into the preceding
    # projection's store -- Backend::matmul_ep -- so they no longer show up as separate ops)
    CHECK({"gdp_mixer", "dsa_kv_append", "dsa_indexer_topk", "dsa_sparse_mqa", "experts",
           "wide_read_norm", "moe_combine"} <= names and bool({"matmul_bf16", "matmul_i8"} & names) and names <= KERNELS,
          f"metal: kernel events for every op class ({sorted(names)})")
    # batched Metal: device-clocked events, emitted before their forward ends, router work
    # issued ahead of the mixer still attributed to its MoE layer, GPU time <= wall time.
    CHECK(all(e.get("clock") == "gpu" for e in kern), "metal kernel events: gpu clock")
    CHECK(all(e["kind"] != "none" for e in kern), "metal kernel events: every op attributed to a layer")
    # (dense-wide round: the router gate(s) + latent down run as one matmul_group, router first: r0)
    moe_mm = {(e["fwd"], e["id"]) for e in kern if e["kind"] == "moe" and
              ((e["name"] in ("matmul_bf16", "matmul_i8") and e.get("r") == 16) or (e["name"] == "matmul_group" and e.get("r0") == 16))}
    CHECK(len(moe_mm) > 0, "metal: router logits (r = n_experts) attributed to their MoE layer")
    fwd_us = {e["fwd"]: e["us"] for e in evs if e["ev"] == "forward"}
    gpu_us = {}
    for e in kern:
        gpu_us[e["fwd"]] = gpu_us.get(e["fwd"], 0) + e["us"]
    over = [f for f, g in gpu_us.items() if f in fwd_us and g > fwd_us[f] + 50 + 0.05 * fwd_us[f]]
    CHECK(set(gpu_us) <= set(fwd_us) and not over, f"metal: per-forward GPU kernel time <= forward wall time ({over[:5]})")
    last_k = max(i for i, e in enumerate(evs) if e["ev"] == "kernel")
    CHECK(any(e["ev"] == "forward" for e in evs[last_k:]), "metal: kernel events are emitted before their forward ends")
    rd = out("metal_run")
    os.makedirs(rd, exist_ok=True)
    os.replace(log, os.path.join(rd, "events.jsonl"))
    run([sys.executable, "-I", os.path.join(ROOT, "tools", "diag_summary.py"), rd])
    n7 = check_summary_md(open(os.path.join(rd, "DIAGNOSTIC_SUMMARY.md")).read(), "metal summary")
    CHECK(n7 >= 6, "metal summary: per-kernel percentiles")
    print(f"    metal: {s and s['decode_tok_s']:.1f} tok/s decode, {len(names)} kernel names, "
          f"{sum(e['ev'] == 'kernel' for e in evs)} kernel events")


# =============================================================================== vision
def write_png(path, width, height, pixels, channels):
    """Minimal PNG writer (8-bit, colour type 2 = RGB / 6 = RGBA, filter 0 rows)."""
    ctype = {3: 2, 4: 6}[channels]
    raw = b"".join(b"\x00" + bytes(pixels[y * width * channels:(y + 1) * width * channels]) for y in range(height))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, ctype, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def image_grid(w, h, patch=14, max_size=1540, merge=2):
    """MC _image_to_num_tokens (Python round = half-to-even), as ChatTemplate::image_grid."""
    ratio = max(w / max_size, h / max_size)
    if ratio > 1:
        w, h = max(round(w / ratio), 1), max(round(h / ratio), 1)
    step = patch * merge
    wt, ht = (w - 1) // step + 1, (h - 1) // step + 1
    return wt, ht, wt * step, ht * step


def read_f32(path):
    a = array.array("f")
    with open(path, "rb") as f:
        a.frombytes(f.read())
    return a


def rel_l2(a, b):
    dd = sum((x - y) ** 2 for x, y in zip(a, b))
    rr = sum(y * y for y in b)
    return math.sqrt(dd / rr) if rr > 0 else math.sqrt(dd)


VISION_KEYS = ("width_tokens", "height_tokens", "tokens", "dim", "resized_width", "resized_height")


def vision_images():
    """A: 61x37 RGBA with varying alpha (composite-over-white path, 3x2 grid). B: 1600x20 RGB
    (downscaled by the 1540 limit: 55x1 grid)."""
    a = out("vis_a.png")
    px = []
    for y in range(37):
        for x in range(61):
            px += [(x * 4 + y) % 256, (y * 7) % 256, (x * y) % 256, (x * 9 + y * 5) % 256]
    write_png(a, 61, 37, px, 4)
    b = out("vis_b.png")
    px = []
    for y in range(20):
        for x in range(1600):
            px += [(x // 7) % 256, (x * 3 + y * 11) % 256, (255 - x // 9) % 256]
    write_png(b, 1600, 20, px, 3)
    return a, b


def test_vision_cli():
    """nemo vision on the synthetic tower: the JSON contract, the raw f32 file, CPU determinism,
    CPU vs Metal; usage / error paths; chat --image end to end."""
    img_a, img_b = vision_images()
    D = 64   # synthetic text dim (tests/orch_synth.hpp MiniDims::D)
    for img, (w, h) in ((img_a, (61, 37)), (img_b, (1600, 20))):
        tag = os.path.basename(img)[:-4]
        f1, log = out(f"{tag}_cpu.f32"), out(f"{tag}_cpu.jsonl")
        rc, so, se = run([ARGS.nemo, "vision", "--weights-dir", vision_model(), "--image", img, "--out", f1, "--json",
                          "--log-file", log])
        lines = [l for l in so.strip().splitlines() if l.strip()]
        s = last_json(so)
        CHECK(rc == 0 and s and s.get("status") == "ok", f"{tag}: vision rc 0 (got {rc}; {(s or {}).get('error')}; {se[-300:]})")
        CHECK(len(lines) == 1, f"{tag}: --json -> exactly one stdout line (got {len(lines)})")
        if not s or s.get("status") != "ok":
            continue
        wt, ht, rw, rh = image_grid(w, h)
        want = {"width_tokens": wt, "height_tokens": ht, "tokens": wt * ht, "dim": D, "resized_width": rw, "resized_height": rh}
        CHECK({k: s.get(k) for k in VISION_KEYS} == want, f"{tag}: grid keys {({k: s.get(k) for k in VISION_KEYS})} == {want}")
        CHECK(s.get("cmd") == "vision" and s.get("exit_code") == 0, f"{tag}: summary cmd vision, exit 0")
        v = read_f32(f1)
        CHECK(len(v) == wt * ht * D, f"{tag}: --out holds tokens*dim f32 ({len(v)} vs {wt * ht * D})")
        CHECK(all(math.isfinite(x) for x in v) and any(x != 0 for x in v), f"{tag}: embeddings finite and nonzero")
        evs = read_log(log)
        check_log_schema(evs, f"{tag} vision log")
        ve = [e for e in evs if e["ev"] == "vision"]
        CHECK(len(ve) == 1 and ve[0].get("tokens") == wt * ht and ve[0].get("image_width") == w and ve[0].get("encode_ms", -1) >= 0,
              f"{tag}: one vision event with the grid + timings")
        f2 = out(f"{tag}_cpu2.f32")
        rc, so, _ = run([ARGS.nemo, "vision", "--weights-dir", vision_model(), "--image", img, "--out", f2])
        lines = [l for l in so.strip().splitlines() if l.strip()]
        CHECK(rc == 0 and len(lines) == 2 and lines[0].startswith("vision: ") and last_json(so).get("tokens") == wt * ht,
              f"{tag}: without --json a human line, then the summary line")
        CHECK(open(f1, "rb").read() == open(f2, "rb").read(), f"{tag}: CPU encode deterministic (bitwise)")
        if ARGS.quick:
            continue
        f3, log3 = out(f"{tag}_metal.f32"), out(f"{tag}_metal.jsonl")
        rc, so, se = run([ARGS.nemo, "vision", "--backend", "metal", "--weights-dir", vision_model(), "--image", img, "--out", f3,
                          "--json", "--log-file", log3, "--log-level", "debug"], timeout=600)
        s3 = last_json(so)
        if s3 and s3.get("status") == "error" and "Metal" in s3.get("error", "") and "device" in s3.get("error", ""):
            print(f"    SKIP metal: no Metal device ({s3['error']})")
            continue
        CHECK(rc == 0 and s3 and {k: s3.get(k) for k in VISION_KEYS} == want, f"{tag}: metal vision rc 0, same grid ({se[-300:]})")
        m = read_f32(f3)
        e = rel_l2(m, v) if len(m) == len(v) else 1.0
        CHECK(e < 1e-4, f"{tag}: metal vs cpu embeddings rel-L2 {e:.2e} < 1e-4")
        evs = read_log(log3)
        check_log_schema(evs, f"{tag} metal vision log")
        names = {k["name"] for k in evs if k["ev"] == "kernel"}
        CHECK({"rope_pairs", "attention", "silu_mul", "gelu_tanh"} <= names <= KERNELS, f"{tag}: metal tower kernel events ({sorted(names)})")
        print(f"    {tag}: {w}x{h} -> {wt}x{ht} tokens; metal vs cpu rel-L2 {e:.2e}; "
              f"encode cpu {s['vision']['encode_ms']:.1f} ms, metal {s3['vision']['encode_ms']:.1f} ms")

    # usage / error paths
    rc, so, _ = run([ARGS.nemo, "vision", "--weights-dir", vision_model(), "--image", img_a])
    s = last_json(so)
    CHECK(rc == 2 and s and s.get("status") == "usage_error" and s.get("cmd") == "vision", f"vision without --out: usage error (rc {rc})")
    rc, so, _ = run([ARGS.nemo, "chat", "--weights-dir", vision_model(), "--image", img_a, "--spec", "lookup"], stdin="hi\n")
    s = last_json(so)
    CHECK(rc == 2 and s and s.get("status") == "usage_error" and "--spec off" in s.get("error", ""),
          f"chat --image --spec lookup: usage error (rc {rc}; {(s or {}).get('error')})")
    rc, so, _ = run([ARGS.nemo, "bench", "--weights-dir", vision_model(), "--image", img_a])
    CHECK(rc == 2, f"bench --image: usage error (rc {rc})")
    rc, so, _ = run([ARGS.nemo, "vision", "--weights-dir", vision_model(), "--image", out("vis_missing.png"), "--out", out("x.f32")])
    s = last_json(so)
    CHECK(rc == 1 and s and s.get("status") == "error" and s.get("tokens") == 0, f"vision, missing image: runtime error (rc {rc})")
    rc, so, _ = run([ARGS.nemo, "vision", "--weights-dir", cpu_model(), "--image", img_a, "--out", out("x.f32")])
    s = last_json(so)
    CHECK(rc == 1 and s and "no vision encoder" in s.get("error", ""), f"vision on a text-only checkpoint: clear error ({(s or {}).get('error')})")

    # chat --image: the image rides on the first user message; a second turn keeps it
    backends = ["cpu"] if ARGS.quick else ["cpu", "metal"]
    for be in backends:
        log = out(f"chat_image_{be}.jsonl")
        rc, so, se = run([ARGS.nemo, "chat", "--backend", be, "--weights-dir", vision_model(), "--image", img_a, "--max-tokens", "4",
                          "--log-file", log] + SMALL, stdin="what is this\n/stats\nand now\n", timeout=600)
        s = last_json(so)
        if be == "metal" and s and s.get("status") == "error" and "Metal" in s.get("error", "") and "device" in s.get("error", ""):
            print(f"    SKIP metal chat: no Metal device ({s['error']})")
            continue
        CHECK(rc == 0 and s and s.get("status") == "ok", f"chat --image ({be}) rc 0 (got {rc}; {(s or {}).get('error')}; {se[-300:]})")
        if not s or s.get("status") != "ok":
            continue
        CHECK(s.get("turns") == 2 and s.get("vision", {}).get("tokens") == 6, f"chat --image ({be}): 2 turns, 6 image tokens in the summary")
        evs = read_log(log)
        check_log_schema(evs, f"chat --image ({be}) log")
        ve = [e for e in evs if e["ev"] == "vision"]
        pre = [e for e in evs if e["ev"] == "phase" and e.get("name") == "prefill"]
        CHECK(len(ve) == 1 and ve[0].get("backend") == be, f"chat --image ({be}): one vision event")
        CHECK(len(pre) == 2 and pre[0]["tokens"] > 2 * 4, f"chat --image ({be}): first prefill carries the image rows")
    # the same conversation without the image: different first-turn prompt (no [IMG] rows)
    rc, so, _ = run([ARGS.nemo, "chat", "--weights-dir", vision_model(), "--max-tokens", "4"] + SMALL, stdin="what is this\n")
    s = last_json(so)
    CHECK(rc == 0 and s and "vision" not in s, f"chat on the vision checkpoint without --image: text-only, no vision block (rc {rc})")


def test_summarizer_math():
    """Hand-made log with known values: nearest-rank percentiles, top-10, hit-rate."""
    rd = out("synthetic_log")
    os.makedirs(rd, exist_ok=True)
    evs = [{"t": 0, "ev": "log_open", "lvl": "info", "schema": "nemo-diag-v1", "wall_epoch_us": 1_700_000_000_000_000, "argv": ["x"]}]
    t = 1000
    hits = misses = 0
    for i in range(1, 101):            # step i takes i ms
        t += i * 1000
        h, m = 3 * i, 100 - i
        hits += h
        misses += m
        evs.append({"t": t, "ev": "token", "lvl": "info", "step": i, "pos": i, "emitted": 1, "ids": [5], "us": i * 1000,
                    "us_per_tok": float(i * 1000), "arena": {"hits": h, "misses": m, "read_bytes": 0, "evict": 0, "used_bytes": 10},
                    "hits_total": hits, "misses_total": misses, "mtp": {"drafted": 0, "accepted": 0, "rejected": 0},
                    "kv_bytes": i, "gdp_bytes": 1, "rss": 1, "footprint": 1})
        evs.append({"t": t, "ev": "layer", "lvl": "debug", "fwd": i, "phase": "decode", "blk": 0, "id": 7, "kind": "moe", "n": 1, "us": i * 10})
    evs.append({"t": t + 1, "ev": "warn", "lvl": "warn", "msg": "slow step", "ctx": {"step": 100}})
    evs.append({"t": t + 2, "ev": "summary", "lvl": "info", "status": "ok", "exit_code": 0, "generated_tokens": 101,
                "arena": {"hits": hits, "misses": misses}, "mtp": {"enabled": False}})
    with open(os.path.join(rd, "events.jsonl"), "w") as f:
        f.write("\n".join(json.dumps(e) for e in evs) + "\n")
    run([sys.executable, "-I", os.path.join(ROOT, "tools", "diag_summary.py"), rd])
    md = open(os.path.join(rd, "DIAGNOSTIC_SUMMARY.md")).read()
    CHECK("| 100 | 50.00 | 95.00 | 99.00 | 100.00 |" in md, "nearest-rank p50/p95/p99/max of 1..100 ms")
    top = [x for x in tables(section(md, "## 5. Top-10 slowest steps")) if "step ms" in x[0]][0]
    CHECK([int(r[0]) for r in top[1]] == list(range(100, 90, -1)), "top-10 = steps 100..91")
    CHECK(top[1][0][9].startswith("moe:7 1.00"), "top-10: slowest layer of the step attributed by time window")
    exp = 100.0 * hits / (hits + misses)
    CHECK(f"| hit-rate over the run (prefill + decode) | {exp:.1f}% |" in md, f"hit-rate {exp:.1f}%")
    CHECK("slow step" in section(md, "## 12. Warn / error inventory"), "warn inventoried")
    CHECK(diag_summary.pct([1, 2, 3, 4], 50) == 2 and diag_summary.pct([7], 99) == 7, "pct() nearest rank")
    # MTP: equal-cost steps emitting 4 vs 1 tokens are NOT stutter; one 5x step IS, and ranks first.
    rd = out("synthetic_mtp_log")
    os.makedirs(rd, exist_ok=True)
    evs = [{"t": 0, "ev": "log_open", "lvl": "info", "schema": "nemo-diag-v1", "wall_epoch_us": 1, "argv": ["x"]}]
    t = 0
    for i in range(1, 8):
        us = 50_000 if i == 5 else 10_000
        em = 4 if i % 2 else 1
        t += us
        evs.append({"t": t, "ev": "token", "lvl": "info", "step": i, "pos": i, "emitted": em, "ids": [5] * em, "us": us,
                    "us_per_tok": us / em, "arena": {}, "mtp": {"drafted": 3, "accepted": em - 1, "rejected": 4 - em}})
    evs.append({"t": t + 1, "ev": "summary", "lvl": "info", "status": "ok", "exit_code": 0, "mtp": {"enabled": True}})
    with open(os.path.join(rd, "events.jsonl"), "w") as f:
        f.write("\n".join(json.dumps(e) for e in evs) + "\n")
    run([sys.executable, "-I", os.path.join(ROOT, "tools", "diag_summary.py"), rd])
    md = open(os.path.join(rd, "DIAGNOSTIC_SUMMARY.md")).read()
    top = [x for x in tables(section(md, "## 5. Top-10 slowest steps")) if "step ms" in x[0]][0]
    CHECK(top[1][0][0] == "5", f"MTP: the 5x step ranks first (got step {top[1][0][0]})")
    CHECK(top[1][1][5] == "1.0x", "MTP: a 1-token step of median cost is 1.0x, not 4x")
    drift = [x for x in tables(section(md, "## 4. Throughput and per-token latency")) if x[0][0] == "quarter"][0]
    CHECK(sum(int(r[1]) for r in drift[1]) == 7, "quarter tables keep every step (7 = sum of quarters)")


def test_arena_warmstart_cli():
    model = cpu_model()
    snap = out("arena_warm.bin")
    if os.path.exists(snap):
        os.remove(snap)
    base = ["--weights-dir", model, "--tokens", "24", "--prompt", "40", "--mtp", "off", "--temp", "0",
            "--ctx", "256", "--arena-mb", "16", "--chunk", "16", "--log-level", "info"]

    def greedy_ids(log):
        evs = read_log(log)
        first = [e["first_token"] for e in evs if e["ev"] == "phase" and e.get("name") == "prefill"]
        ids = [first[-1]] if first else []
        for e in evs:
            if e["ev"] == "token":
                ids += e.get("ids", [])
        return ids

    # Cold run (snapshot missing): silent cold start, snapshot written on clean exit.
    log1 = out("warm_cold.jsonl")
    rc, so, se = run([ARGS.nemo, "bench"] + base + ["--arena-warm-file", snap, "--log-file", log1])
    s1 = last_json(so)
    CHECK(rc == 0, f"warmstart cold rc 0 (got {rc}; {se[-200:]})")
    check_summary(s1, "warmstart cold")
    CHECK(s1.get("arena_warm", {}).get("missing") is True and not s1["arena_warm"].get("ok"), "cold: snapshot missing")
    CHECK(s1["arena"]["misses"] > 0 and s1["arena"]["bytes_read"] > 0, "cold: misses/reads > 0")
    CHECK(os.path.exists(snap) and os.path.getsize(snap) >= 96 + 16, "cold: snapshot file written on clean exit")
    ids1 = greedy_ids(log1)
    CHECK(len(ids1) >= 20, f"cold: captured greedy token ids ({len(ids1)})")

    # Omitted percentage restores the hottest half. Zero validates without
    # issuing restore reads. The saved snapshot stays fixed across these cases.
    frozen = open(snap, "rb").read()
    entries = s1["arena_warm"]["saved_entries"]
    CHECK(entries > 1, "multiple experts to restore")
    for pct, flags in [(50, []), (0, ["--arena-restore-pct", "0"])]:
        log = out(f"warm_{pct}.jsonl")
        rc, so, _ = run([ARGS.nemo, "bench"] + base + flags + [
            "--arena-warm-file", snap, "--arena-warm-save", "off", "--log-file", log])
        w = last_json(so)["arena_warm"]
        a = next(e["arena"] for e in read_log(log) if e["ev"] == "init")
        CHECK(rc == 0 and w["ok"] and not w["saved"] and not w["warm_failed"], f"{pct}% valid snapshot")
        CHECK(a["warm_restore_pct"] == w["restore_pct"] == pct, f"{pct}% reported")
        CHECK(a["warm_entries"] == w["restored"] == entries * pct // 100, f"{pct}% slots")
        CHECK(a["warm_bytes"] == w["warm_bytes"] == w["expected_bytes"], f"{pct}% bytes")
        CHECK(greedy_ids(log) == ids1 and open(snap, "rb").read() == frozen, f"{pct}% exact IDs and intact snapshot")
    for value in ("-1", "101", "25.5", "4294967296"):
        rc, _, _ = run([ARGS.nemo, "bench"] + base + ["--arena-warm-file", snap, "--arena-restore-pct", value])
        CHECK(rc == 2, f"reject invalid percentage {value}")

    # Explicit full restore retains the original zero-miss behavior.
    log2 = out("warm_hot.jsonl")
    rc, so, se = run([ARGS.nemo, "bench"] + base + ["--arena-warm-file", snap, "--arena-restore-pct", "100", "--log-file", log2])
    s2 = last_json(so)
    CHECK(rc == 0, f"warmstart warm rc 0 (got {rc}; {se[-200:]})")
    check_summary(s2, "warmstart warm")
    aw = s2.get("arena_warm", {})
    CHECK(aw["restore_pct"] == 100 and aw["restored"] == entries, "explicit 100% override")
    CHECK(aw.get("ok") is True and aw.get("restored", 0) > 0 and aw.get("saved") is True, "warm: restored + saved")
    CHECK(aw.get("warm_failed", 1) == 0 and aw.get("warm_bytes", 0) == aw.get("expected_bytes", -1), "warm: all bytes landed")
    CHECK(s2["arena"]["misses"] == 0 and s2["arena"]["prefetch_issued"] == 0 and s2["arena"]["bytes_read"] == 0,
          f"warm: misses 0 / prefetch 0 / read 0 (got {s2['arena']})")
    CHECK(s2["arena"].get("warm_restored", 0) == aw.get("restored"), "warm: arena warm_restored counters agree")
    CHECK(greedy_ids(log2) == ids1, "warm: greedy ids bitwise identical to cold")
    evs2 = read_log(log2)
    init2 = next(e for e in evs2 if e["ev"] == "init")
    CHECK(init2["arena"]["warmstart"] is True and init2["arena"]["warm_ok"] is True, "warm: init event warm fields")
    CHECK(init2["arena"]["warm_io_threads"] == 8 and init2["arena"]["warm_reader_nocache"] is True,
          "warm: private 8-thread F_NOCACHE reader reported")

    # --no-arena-warm matches the cold baseline and leaves the snapshot alone.
    before = open(snap, "rb").read()
    log3 = out("warm_off.jsonl")
    rc, so, _ = run([ARGS.nemo, "bench"] + base + ["--arena-warm-file", snap, "--no-arena-warm", "--log-file", log3])
    s3 = last_json(so)
    CHECK(rc == 0 and s3["status"] == "ok", "warm off: rc 0")
    CHECK("arena_warm" not in s3 and s3["arena"]["misses"] == s1["arena"]["misses"], "warm off: cold stats")
    CHECK(greedy_ids(log3) == ids1, "warm off: greedy ids identical")
    CHECK(open(snap, "rb").read() == before, "warm off: snapshot untouched")

    # Corrupt snapshot header -> warning + cold fallback, identical output; clean exit rewrites it.
    with open(snap, "rb") as f:
        bad = bytearray(f.read())
    bad[0] ^= 0xFF
    with open(snap, "wb") as f:
        f.write(bad)
    log4 = out("warm_corrupt.jsonl")
    rc, so, se = run([ARGS.nemo, "bench"] + base + ["--arena-warm-file", snap, "--log-file", log4])
    s4 = last_json(so)
    CHECK(rc == 0 and s4["status"] == "ok", "corrupt: run succeeds")
    CHECK(s4.get("arena_warm", {}).get("ok") is False and s4["arena_warm"].get("missing") is False, "corrupt: rejected")
    CHECK("bad magic" in s4["arena_warm"].get("error", ""), f"corrupt: reason ({s4.get('arena_warm')})")
    CHECK(s4["arena"]["misses"] == s1["arena"]["misses"] and greedy_ids(log4) == ids1, "corrupt: cold stats + same ids")
    evs4 = read_log(log4)
    CHECK(any(e["ev"] == "warn" and "warm-start snapshot rejected" in e.get("msg", "") for e in evs4),
          "corrupt: warn event recorded")
    CHECK(open(snap, "rb").read()[:8] == b"NEMOAW01", "corrupt: rewritten at clean exit")

    # Missing snapshot -> silent cold start, identical output.
    os.remove(snap)
    log5 = out("warm_missing.jsonl")
    rc, so, _ = run([ARGS.nemo, "bench"] + base + ["--arena-warm-file", snap, "--log-file", log5])
    s5 = last_json(so)
    CHECK(rc == 0 and s5["status"] == "ok", "missing: rc 0")
    CHECK(s5.get("arena_warm", {}).get("missing") is True and s5["arena"]["misses"] == s1["arena"]["misses"],
          "missing: silent cold start")
    CHECK(greedy_ids(log5) == ids1, "missing: greedy ids identical")

    # Chat /quit writes the snapshot; interval save suppressed when the interval has not elapsed;
    # SIGINT does not overwrite an existing snapshot.
    os.remove(snap)
    log6 = out("warm_chat.jsonl")
    chat_args = ["--weights-dir", model, "--mtp", "off", "--max-tokens", "6", "--ctx", "256", "--arena-mb", "16",
                 "--chunk", "16", "--arena-warm-file", snap, "--arena-warm-interval", "1000", "--log-file", log6]
    rc, so, _ = run([ARGS.nemo, "chat"] + chat_args, stdin="hello world\nsecond turn please\n/quit\n")
    CHECK(rc == 0 and last_json(so)["status"] == "ok", "chat: rc 0 with warmstart")
    CHECK(os.path.exists(snap) and open(snap, "rb").read()[:8] == b"NEMOAW01", "chat /quit: snapshot written")
    evs6 = read_log(log6)
    saves6 = [e for e in evs6 if e["ev"] == "arena_warm_save"]
    CHECK(len(saves6) == 1 and saves6[0].get("trigger") == "exit", "chat: interval 1000 -> only exit save")

    snap_before = open(snap, "rb").read()
    log7 = out("warm_sigint.jsonl")
    p = subprocess.Popen([ARGS.nemo, "bench", "--weights-dir", model, "--tokens", "100000", "--prompt", "16",
                          "--ctx", "100000", "--arena-mb", "1", "--arena-warm-file", snap, "--log-file", log7],
                         stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    time.sleep(0.7)
    p.send_signal(signal.SIGINT)
    so, _ = p.communicate(timeout=60)
    s7 = last_json(so)
    CHECK(p.returncode == 130 and s7 and s7["status"] == "interrupted", f"SIGINT: interrupted (rc {p.returncode})")
    CHECK(open(snap, "rb").read() == snap_before, "SIGINT: snapshot not overwritten")
    print(f"    warm-start CLI: cold misses {s1['arena']['misses']}, warm restored {aw.get('restored')} entries / "
          f"{aw.get('warm_bytes')} B, misses 0; greedy ids {len(ids1)} equal; corrupt/missing/chat/SIGINT ok")


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemo", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", default="opt")
    ARGS = ap.parse_args()
    ARGS.nemo = os.path.abspath(ARGS.nemo)
    tests = [
        ("chat REPL: piped prompt -> tokens, /stats, 2 turns", test_chat_piped),
        ("chat REPL: MTP auto, default info level", test_chat_mtp),
        ("bench: JSONL schema + accounting identities", test_bench_schema),
        ("bench: log levels / kernel-events auto", test_bench_levels),
        ("prefetch vote / first-MoE / mtp-append kv: CLI + replay", test_prefetch_vote_cli),
        ("prefetch budget / demote on|off: CLI + replay --budget", test_prefetch_budget_cli),
        ("error paths -> summary with error inventoried", test_errors),
        ("signals: SIGINT graceful, SIGSEGV crash record", test_signals),
        ("arena warm-start: CLI cold/warm A/B, fallback, chat/SIGINT", test_arena_warmstart_cli),
        ("vision: nemo vision JSON + f32 file, errors, chat --image", test_vision_cli),
    ]
    if not ARGS.quick:
        tests += [
            ("summarizer: percentiles / top-10 / hit-rate math", test_summarizer_math),
            ("harness: live_diag.sh bench -> DIAGNOSTIC_SUMMARY.md", test_harness_bench),
            ("harness: chat piped + engine error path", test_harness_chat_and_error),
            ("harness: kill -9 leaves no orphaned sampler", test_harness_killed),
            ("metal backend: kernel events + summary", test_metal),
        ]
    passed = 0
    for name, fn in tests:
        before = G["failed"]
        t0 = time.time()
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            G["failed"] += 1
            print(f"    EXCEPTION: {type(e).__name__}: {e}", flush=True)
        ok = G["failed"] == before
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<58} {1000 * (time.time() - t0):9.1f} ms", flush=True)
    print(f"{passed}/{len(tests)} tests passed, {G['checks']} checks, {G['failed']} failed")
    return 0 if G["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
