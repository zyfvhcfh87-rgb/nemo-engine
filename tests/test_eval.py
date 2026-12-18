#!/usr/bin/env python3
"""Integration tests for `nemo eval` (teacher-forced perplexity + multiple-choice scoring).

SYNTHETIC mini-models only (build/diag_synth writes them into the scratch dir); nothing here
opens weights/** or ~/Downloads/**. Python stdlib only.

Independent oracles:
  * token counts: build/tok_cli (tests/tok_cli.cpp, NemoTokenizer driven directly) on the same text;
    per-token bytes from the synthetic tekken.json;
  * NLL: `nemo bench --logits-ref REF --logits-dump DUMP` teacher-forces the decode-step path
    (one token per forward) over the same tokens and dumps every readout's logits; the NLL is
    recomputed here in float64 and compared with eval's chunked logits_all path.

usage: test_eval.py --nemo BUILD/nemo --tok-cli BUILD/tok_cli --scratch DIR [--tag NAME] [--quick]
  --quick   skip the Metal + SIGINT tests (the sanitizer pass uses this)
"""
import argparse
import base64
import json
import math
import os
import signal
import struct
import subprocess
import sys
import time

G = {"checks": 0, "failed": 0}
ARGS = None


def CHECK(cond, what):
    G["checks"] += 1
    if not cond:
        G["failed"] += 1
        print(f"    CHECK FAILED: {what}", flush=True)
    return bool(cond)


def run(cmd, stdin=None, timeout=600):
    e = dict(os.environ)
    e.setdefault("ASAN_OPTIONS", "abort_on_error=1:detect_leaks=0")
    e.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
    p = subprocess.run(cmd, input=stdin, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout, env=e)
    return p.returncode, p.stdout, p.stderr


def last_json(stdout):
    lines = [l for l in stdout.strip().splitlines() if l.strip()]
    try:
        return json.loads(lines[-1]) if lines else None
    except json.JSONDecodeError:
        return None


def read_log(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def cpu_model():
    return os.path.join(ARGS.scratch, "cpu")


def metal_model():
    return os.path.join(ARGS.scratch, "metal")


def out(name):
    return os.path.join(ARGS.scratch, f"{ARGS.tag}_{name}")


def write(name, data):
    p = out(name)
    with open(p, "wb") as f:
        f.write(data if isinstance(data, bytes) else data.encode("utf-8"))
    return p


# --arena-warm off: never read / write the user's ~/.cache warm-start snapshot from a test.
SMALL = ["--arena-mb", "16", "--chunk", "16", "--arena-warm", "off"]
# Words of the synthetic vocabulary, punctuation, digits and multi-byte UTF-8 (byte accounting).
CORPUS = ("hello world. The quick brown fox jumps over the lazy dog; caf\u00e9 na\u00efve \u2014 r\u00e9sum\u00e9 "
          "42 1234567 tokens!\nSYSTEM high low max effort reasoning \U0001F600 done.\n") * 4
METRICS = ("corpus_tokens", "tokens_scored", "bytes_scored", "forwarded_tokens", "nll_sum", "mean_nll", "ppl", "bpb",
           "top1", "top1_acc", "windows", "window_ppl")


def tokenize(text):
    """ids of NemoTokenizer::encode(text) (no BOS) via build/tok_cli on the synthetic tekken.json."""
    b = text.encode("utf-8") if isinstance(text, str) else text
    p = subprocess.run([ARGS.tok_cli, os.path.join(cpu_model(), "tekken.json")], input=struct.pack("<I", len(b)) + b,
                       capture_output=True, timeout=60)
    lines = p.stdout.decode("utf-8").splitlines()
    field = lines[1].split("\t")[0]
    return [int(x) for x in field.split()] if field.strip() else []


_TB = None


def token_bytes(i):
    global _TB
    if _TB is None:
        with open(os.path.join(cpu_model(), "tekken.json"), encoding="utf-8") as f:
            tk = json.load(f)
        ns = tk["config"]["default_num_special_tokens"]
        _TB = {ns + v["rank"]: base64.b64decode(v["token_bytes"]) for v in tk["vocab"]}
    return _TB[i]


def plan(n, ctx, stride, max_windows=0):
    """Reference window plan (eval.hpp): (begin, end, score_from)."""
    ws, prev, a = [], 0, 0
    while True:
        end = min(a + ctx, n)
        ws.append((a, end, max(a, prev)))
        prev = end
        if end >= n or (max_windows and len(ws) == max_windows):
            return ws
        a += stride


def eval_ppl(model, corpus, extra=(), backend="cpu", log=None, json_only=True):
    cmd = [ARGS.nemo, "eval", "--weights-dir", model, "--corpus", corpus, "--backend", backend] + SMALL + list(extra)
    if json_only:
        cmd.append("--json")
    if log:
        cmd += ["--log-file", log]
    return run(cmd)


def metrics(s):
    return {k: s.get(k) for k in METRICS}


# ------------------------------------------------------------------- oracle: bench decode path
def oracle_nll(model, tokens, tag):
    """Teacher-force `tokens` after BOS through bench's decode path; float64 NLL / top-1 per token."""
    V = 2048
    ref = out(f"oracle_{tag}.ref")
    with open(ref, "wb") as f:
        f.write(b"NEMOLG1\0" + struct.pack("<i", V))
        zero = bytes(4 * V)
        for t in tokens:
            f.write(zero + struct.pack("<i", t))
    dump = out(f"oracle_{tag}.dump")
    rc, so, se = run([ARGS.nemo, "bench", "--weights-dir", model, "--prompt-file", write(f"oracle_{tag}.txt", "x"),
                      "--prompt", "1", "--tokens", str(len(tokens)), "--logits-ref", ref, "--logits-dump", dump,
                      "--log-level", "warn", "--ctx", str(len(tokens) + 16)] + SMALL)
    if not CHECK(rc == 0, f"oracle bench rc 0 (got {rc}; {se[-300:]})"):
        return None
    nll, top1 = [], []
    with open(dump, "rb") as f:
        CHECK(f.read(8) == b"NEMOLG1\0" and struct.unpack("<i", f.read(4))[0] == V, "oracle dump header")
        for t in tokens:
            row = struct.unpack(f"<{V}f", f.read(4 * V))
            f.read(4)
            m = max(row)
            lse = m + math.log(sum(math.exp(x - m) for x in row))
            nll.append(lse - row[t])
            top1.append(1 if row.index(m) == t else 0)
    return nll, top1


# =============================================================================== tests
def test_ppl_basic():
    corpus = write("corpus.txt", CORPUS)
    ids = tokenize(CORPUS)
    n = len(ids)
    log = out("ppl.jsonl")
    rc, so, se = eval_ppl(cpu_model(), corpus, ["--ctx-len", "4096"], log=log)
    s = last_json(so)
    CHECK(rc == 0 and s and s.get("status") == "ok", f"eval ppl rc 0 (got {rc}; {se[-400:]})")
    if not s:
        return
    CHECK(len([l for l in so.splitlines() if l.strip()]) == 1, "--json: stdout is the summary line only")
    CHECK(s["cmd"] == "eval" and s["mode"] == "ppl", "summary cmd eval / mode ppl")
    CHECK(s["corpus_tokens"] == n == s["tokens_scored"], f"corpus tokens == tok_cli count {n} == scored ({s['corpus_tokens']}, {s['tokens_scored']})")
    nbytes = len(CORPUS.encode("utf-8"))
    CHECK(s["corpus_bytes"] == nbytes == s["bytes_scored"] == s["token_bytes"], f"bytes: file {nbytes} == scored == token bytes")
    CHECK(sum(len(token_bytes(i)) for i in ids) == nbytes, "fixture: token bytes add up to the file")
    CHECK(s["windows"] == 1 and s["windows_planned"] == 1 and s["forwarded_tokens"] == n, "one window, n forwarded (BOS + n-1)")
    CHECK(math.isfinite(s["ppl"]) and s["ppl"] > 1.0, f"ppl finite and > 1 ({s['ppl']})")
    CHECK(abs(s["mean_nll"] - s["nll_sum"] / n) <= 1e-12 * abs(s["mean_nll"]), "mean_nll = nll_sum / tokens")
    CHECK(abs(s["ppl"] - math.exp(s["mean_nll"])) <= 1e-9 * s["ppl"], "ppl = exp(mean_nll)")
    CHECK(abs(s["bpb"] - s["nll_sum"] / math.log(2) / nbytes) <= 1e-12 * s["bpb"], "bpb = nll_sum / ln2 / bytes")
    CHECK(0 <= s["top1"] <= n and abs(s["top1_acc"] - s["top1"] / n) < 1e-12, "top1_acc = top1 / tokens")
    w = s["window_ppl"]
    CHECK(w["min"] == w["median"] == w["max"] and abs(w["max"] - s["ppl"]) <= 1e-9 * s["ppl"], "1 window: window ppl == ppl")
    for k in ("eval_ms", "tok_s", "load_ms", "wall_ms", "warnings", "errors", "backend", "weights_dir", "config", "peak", "arena",
              "ctx_len", "stride", "bos_id", "dense_quant"):
        CHECK(k in s, f"summary has {k}")
    c = s.get("config", {})
    CHECK(c.get("dense") == "int8" and c.get("lm_head") == "int8" and c.get("dense_skip") == "router" and "mma_dense" in c
          and c.get("chunk") == 16 and c.get("ctx") == n, f"config echoes the engine flags; --ctx auto-sized to the "
                                                           f"longest window = min(--ctx-len, tokens) ({c})")
    CHECK(s["peak"]["rss"] > 0 and s["eval_ms"] > 0 and s["tok_s"] > 0, "peak rss / timing")
    evs = read_log(log)
    CHECK(evs[0]["ev"] == "log_open" and evs[-1]["ev"] == "summary" and evs[-1]["status"] == "ok", "log framed by log_open / summary")
    CHECK(sum(e["ev"] == "eval" for e in evs) == 1 and sum(e["ev"] == "eval_window" for e in evs) == 1, "eval + 1 eval_window event")
    ew = next(e for e in evs if e["ev"] == "eval_window")
    CHECK(ew["scored"] == n and ew["input"] == n and ew["begin"] == 0 and ew["end"] == n, f"eval_window fields ({ew})")
    print(f"    ppl {s['ppl']:.3f} (mean nll {s['mean_nll']:.4f}, bpb {s['bpb']:.4f}, top1 {s['top1_acc']:.3f}) over {n} tokens / "
          f"{nbytes} bytes, {s['tok_s']:.0f} tok/s")


def test_ppl_oracle():
    """eval's chunked logits_all path == bench's teacher-forced decode path, per window."""
    corpus = write("corpus.txt", CORPUS)
    ids = tokenize(CORPUS)
    n = len(ids)
    for ctx, stride in ((4096, 0), (64, 0), (64, 24)):
        extra = ["--ctx-len", str(ctx)] + (["--stride", str(stride)] if stride else [])
        rc, so, se = eval_ppl(cpu_model(), corpus, extra)
        s = last_json(so)
        if not CHECK(rc == 0 and s and s["status"] == "ok", f"eval {extra} rc 0 ({se[-300:]})"):
            continue
        want_nll, want_top1, scored = 0.0, 0, 0
        for wi, (a, e, sf) in enumerate(plan(n, ctx, stride or ctx)):
            got = oracle_nll(cpu_model(), ids[a:e], f"{ctx}_{stride}_{wi}")
            if got is None:
                return
            want_nll += sum(got[0][sf - a:])
            want_top1 += sum(got[1][sf - a:])
            scored += e - sf
        CHECK(scored == n == s["tokens_scored"], f"{extra}: every token scored once ({scored})")
        d = abs(s["nll_sum"] - want_nll)
        CHECK(d <= 1e-6 * n, f"{extra}: nll_sum {s['nll_sum']!r} == oracle {want_nll!r} (|d| {d:.3g})")
        CHECK(s["top1"] == want_top1, f"{extra}: top1 {s['top1']} == oracle {want_top1}")
        print(f"    {extra or ['default']}: {s['windows']} window(s), nll_sum {s['nll_sum']:.6f} vs decode-path oracle |d| {d:.2e}, "
              f"top1 {s['top1']}/{n}")


def test_ppl_windows():
    corpus = write("corpus.txt", CORPUS)
    ids = tokenize(CORPUS)
    n = len(ids)
    CHECK(n > 200, f"fixture: corpus has > 200 tokens ({n})")
    cases = [(64, 0, 0), (64, 32, 0), (50, 7, 0), (64, 0, 2), (64, 32, 3), (n, 0, 0), (n + 100, 0, 0)]
    for ctx, stride, mw in cases:
        extra = ["--ctx-len", str(ctx)] + (["--stride", str(stride)] if stride else []) + (["--max-windows", str(mw)] if mw else [])
        log = out("win.jsonl")
        rc, so, se = eval_ppl(cpu_model(), corpus, extra, log=log)
        s = last_json(so)
        if not CHECK(rc == 0 and s and s["status"] == "ok", f"{extra}: rc 0 ({se[-300:]})"):
            continue
        ws = plan(n, ctx, stride or ctx, mw)
        full = plan(n, ctx, stride or ctx)
        scored = sum(e - sf for a, e, sf in ws)
        CHECK(s["windows"] == len(ws) and s["windows_planned"] == len(ws), f"{extra}: windows {s['windows']} == {len(ws)}")
        CHECK(s["tokens_scored"] == scored, f"{extra}: tokens scored {s['tokens_scored']} == {scored}")
        CHECK(s["forwarded_tokens"] == sum(e - a for a, e, sf in ws), f"{extra}: forwarded tokens")
        CHECK(s["stride"] == (stride or ctx) and s["ctx_len"] == ctx, f"{extra}: stride/ctx_len echoed")
        sb = sum(len(token_bytes(i)) for a, e, sf in ws for i in ids[sf:e])
        CHECK(s["bytes_scored"] == sb, f"{extra}: bytes scored {s['bytes_scored']} == token bytes of the scored region {sb}")
        CHECK(s["config"]["ctx"] == min(ctx, n), f"{extra}: --ctx auto-sized to min(--ctx-len, tokens) ({s['config']['ctx']})")
        evs = [e for e in read_log(log) if e["ev"] == "eval_window"]
        CHECK([(e["begin"], e["end"], e["score_from"]) for e in evs] == [tuple(w) for w in ws], f"{extra}: eval_window ranges")
        CHECK(abs(sum(e["nll_sum"] for e in evs) - s["nll_sum"]) <= 1e-9 * abs(s["nll_sum"]), f"{extra}: window nll sums add up")
        wp = sorted(e["ppl"] for e in evs)
        CHECK(abs(s["window_ppl"]["min"] - wp[0]) <= 1e-9 * wp[0] and abs(s["window_ppl"]["max"] - wp[-1]) <= 1e-9 * wp[-1],
              f"{extra}: window ppl min/max")
        if mw == 0:
            CHECK(len(ws) == len(full) and scored == n, f"{extra}: full coverage")
    # sliding windows give every scored token more context: the mean NLL must change
    s_dis = last_json(eval_ppl(cpu_model(), corpus, ["--ctx-len", "64"])[1])
    s_sl = last_json(eval_ppl(cpu_model(), corpus, ["--ctx-len", "64", "--stride", "16"])[1])
    CHECK(s_dis and s_sl and s_dis["tokens_scored"] == s_sl["tokens_scored"] == n and s_dis["nll_sum"] != s_sl["nll_sum"],
          "stride 16 vs disjoint: same tokens scored, different context -> different NLL")
    print(f"    {len(cases)} window plans checked against the reference plan (n = {n})")


def test_ppl_deterministic():
    corpus = write("corpus.txt", CORPUS)
    a = last_json(eval_ppl(cpu_model(), corpus, ["--ctx-len", "96"])[1])
    b = last_json(eval_ppl(cpu_model(), corpus, ["--ctx-len", "96"])[1])
    CHECK(a and b and metrics(a) == metrics(b), "two runs: identical metrics (exact)")
    c = last_json(eval_ppl(cpu_model(), corpus, ["--ctx-len", "96", "--chunk", "64"])[1])
    CHECK(c and c["nll_sum"] == a["nll_sum"] and c["top1"] == a["top1"], f"--chunk 64 vs 16: bitwise same NLL on CPU "
                                                                          f"({c and c['nll_sum']!r} vs {a and a['nll_sum']!r})")
    rc, so, se = run([ARGS.nemo, "eval", "--weights-dir", cpu_model(), "--corpus", corpus, "--ctx-len", "96", "--temp", "0.3",
                      "--seed", "99", "--json"] + SMALL)
    d = last_json(so)
    CHECK(d and d["nll_sum"] == a["nll_sum"], "sampling flags have no effect (no sampling in eval)")


def test_ppl_quant_variants():
    corpus = write("corpus.txt", CORPUS)
    base = last_json(eval_ppl(cpu_model(), corpus, ["--ctx-len", "128"])[1])
    rows = [("int8 (default)", base)]
    for name, extra in (("--dense bf16", ["--dense", "bf16"]), ("--lm-head bf16", ["--lm-head", "bf16"]),
                        ("--dense-skip none", ["--dense-skip", "none"]),
                        ("--dense bf16 --lm-head bf16", ["--dense", "bf16", "--lm-head", "bf16"])):
        rc, so, se = eval_ppl(cpu_model(), corpus, ["--ctx-len", "128"] + extra)
        s = last_json(so)
        if not CHECK(rc == 0 and s and s["status"] == "ok", f"{name}: rc 0 ({se[-300:]})"):
            continue
        rows.append((name, s))
        CHECK(s["tokens_scored"] == base["tokens_scored"], f"{name}: same tokens scored")
        rel = abs(s["mean_nll"] - base["mean_nll"]) / base["mean_nll"]
        CHECK(math.isfinite(s["ppl"]) and rel < 0.05, f"{name}: mean NLL within 5% of the int8 default (rel {rel:.2e})")
    d = dict(rows)
    CHECK(d.get("--dense bf16", {}).get("config", {}).get("dense") == "bf16" and
          d.get("--dense bf16", {}).get("dense_quant", {}).get("int8_tensors") == 0, "--dense bf16: no int8 tensors, echoed")
    CHECK(d.get("--lm-head bf16", {}).get("config", {}).get("lm_head") == "bf16", "--lm-head bf16 echoed")
    CHECK(base["dense_quant"]["int8_tensors"] > 0, "default: int8 dense tensors")
    CHECK(d.get("--dense bf16", {}).get("nll_sum") != base["nll_sum"], "--dense bf16 changes the NLL (the gate can see quantization)")
    for name, s in rows:
        print(f"    {name:<28} ppl {s['ppl']:.4f}  mean nll {s['mean_nll']:.6f}  top1 {s['top1_acc']:.4f}  "
              f"(d nll {s['mean_nll'] - base['mean_nll']:+.2e})")


def test_metal():
    corpus = write("corpus.txt", CORPUS)
    res = {}
    for be in ("cpu", "metal"):
        for name, extra in (("exact", ["--dense", "bf16", "--lm-head", "bf16", "--dense-wide", "off", "--mma-dense", "off"]),
                            ("default", [])):
            rc, so, se = eval_ppl(metal_model(), corpus, ["--ctx-len", "128"] + extra, backend=be)
            s = last_json(so)
            if s and s.get("status") == "error" and "Metal" in s.get("error", "") and "device" in s.get("error", ""):
                print(f"    SKIP: no Metal device ({s['error']})")
                return
            CHECK(rc == 0 and s and s["status"] == "ok", f"{be}/{name}: rc 0 ({(s or {}).get('error')}; {se[-300:]})")
            res[(be, name)] = s
    for name in ("exact", "default"):
        c, m = res.get(("cpu", name)), res.get(("metal", name))
        if not (c and m):
            continue
        CHECK(m["backend"] == "metal" and c["tokens_scored"] == m["tokens_scored"], f"{name}: same tokens scored")
        rel = abs(c["mean_nll"] - m["mean_nll"]) / c["mean_nll"]
        CHECK(rel < 1e-2, f"{name}: CPU vs Metal mean NLL within 1% (rel {rel:.2e})")
        CHECK(abs(c["top1"] - m["top1"]) <= max(2, c["tokens_scored"] // 50), f"{name}: top1 CPU {c['top1']} vs Metal {m['top1']}")
        print(f"    {name:<8} cpu ppl {c['ppl']:.5f} | metal ppl {m['ppl']:.5f} | rel d mean nll {rel:.2e} | "
              f"top1 {c['top1']} vs {m['top1']} | metal {m['tok_s']:.0f} tok/s")
    # MCQ on Metal: runs and agrees on the picks with CPU in the exact configuration
    mcq = write("mcq_metal.jsonl", "\n".join(json.dumps(it) for it in MCQ_ITEMS) + "\n")
    picks = {}
    for be in ("cpu", "metal"):
        log = out(f"mcq_{be}.log")
        rc, so, se = run([ARGS.nemo, "eval", "--weights-dir", metal_model(), "--mcq", mcq, "--backend", be, "--json", "--log-file", log,
                          "--dense", "bf16", "--lm-head", "bf16", "--dense-wide", "off", "--mma-dense", "off"] + SMALL)
        s = last_json(so)
        CHECK(rc == 0 and s and s["status"] == "ok", f"mcq {be}: rc 0 ({se[-300:]})")
        picks[be] = [e["nll"] for e in read_log(log) if e["ev"] == "eval_item"]
    if picks.get("cpu") and picks.get("metal"):
        worst = max(abs(a - b) / max(1.0, abs(a)) for x, y in zip(picks["cpu"], picks["metal"]) for a, b in zip(x, y))
        CHECK(worst < 2e-2, f"mcq: per-choice NLL CPU vs Metal within 2% (worst {worst:.2e})")
        print(f"    mcq cpu vs metal: worst per-choice rel |d| {worst:.2e}")


MCQ_ITEMS = [
    {"question": "hello?", "choices": ["world", "fox", "dog", "max"], "answer": 0},
    {"question": "What follows hello", "choices": ["the lazy dog", "world", "effort"], "answer": "B"},
    {"question": "Pick one", "choices": ["same", "same"], "answer": 1},
    {"question": "Identical pair", "choices": ["x y", "x y"], "answer": 0},
    {"question": "caf\u00e9?", "choices": ["na\u00efve", "r\u00e9sum\u00e9", "\U0001F600"], "answer": "c"},
    {"question": "numbers", "choices": ["42", "1234567", "7"], "answer": 2},
]


def eval_mcq(path, extra=(), log=None, model=None):
    cmd = [ARGS.nemo, "eval", "--weights-dir", model or cpu_model(), "--mcq", path, "--json"] + SMALL + list(extra)
    if log:
        cmd += ["--log-file", log]
    return run(cmd)


def items_of(log):
    return [e for e in read_log(log) if e["ev"] == "eval_item"]


def test_mcq_basic():
    path = write("mcq.jsonl", "\n".join(json.dumps(it) for it in MCQ_ITEMS) + "\n\n")
    log = out("mcq.jsonl.log")
    rc, so, se = eval_mcq(path, log=log)
    s = last_json(so)
    if not CHECK(rc == 0 and s and s["status"] == "ok", f"mcq rc 0 ({se[-400:]})"):
        return
    CHECK(s["cmd"] == "eval" and s["mode"] == "mcq" and s["format"] == "cloze" and s["n_shot"] == 0 and s["reuse"] is True,
          "summary: mode mcq, cloze, 0-shot, reuse")
    CHECK(s["items"] == s["items_total"] == len(MCQ_ITEMS), f"items {s['items']}")
    its = items_of(log)
    CHECK(len(its) == len(MCQ_ITEMS), "one eval_item event per item")
    answers = [0, 1, 1, 0, 2, 2]
    correct = ties = correct_norm = 0
    conf = [[0] * 4 for _ in range(4)]
    margins, ncorr, ncorr_tok = [], [], []
    for it, ans, src in zip(its, answers, MCQ_ITEMS):
        nll = it["nll"]
        CHECK(len(nll) == len(src["choices"]) and all(math.isfinite(x) and x > 0 for x in nll), f"item {it['i']}: finite NLLs")
        mn = min(nll)
        pred = nll.index(mn)
        tie = nll.count(mn) > 1
        CHECK(it["answer"] == ans and it["pred"] == pred and it["tie"] == tie and it["correct"] == (pred == ans),
              f"item {it['i']}: answer/pred/tie/correct ({it})")
        norm = [x / len((" " + c).encode("utf-8")) for x, c in zip(nll, src["choices"])]
        CHECK(it["pred_norm"] == norm.index(min(norm)), f"item {it['i']}: pred_norm = argmin NLL / continuation bytes")
        correct += pred == ans
        correct_norm += it["pred_norm"] == ans
        ties += tie
        conf[ans][pred] += 1
        margins.append(min(x for k, x in enumerate(nll) if k != ans) - nll[ans])
        ncorr.append(nll[ans])
        ncorr_tok.append(nll[ans] / it["tokens"][ans])
    CHECK(s["correct"] == correct and abs(s["accuracy"] - correct / len(its)) < 1e-12, f"accuracy {s['accuracy']} == {correct}/{len(its)}")
    CHECK(s["correct_norm"] == correct_norm, "accuracy_norm bookkeeping")
    CHECK(s["ties"] == ties and ties >= 2, f"ties {s['ties']} == {ties} (the two identical-choice items)")
    CHECK(s["confusion"] == [r[:4] for r in conf] and s["pred_hist"] == [sum(r[k] for r in conf) for k in range(4)]
          and s["answer_hist"] == [sum(conf[k]) for k in range(4)], f"confusion / histograms ({s['confusion']})")
    CHECK(abs(s["mean_margin"] - sum(margins) / len(margins)) < 1e-9, "mean margin")
    CHECK(abs(s["mean_nll_correct"] - sum(ncorr) / len(ncorr)) < 1e-9, "mean NLL of the correct continuation")
    CHECK(abs(s["mean_nll_correct_tok"] - sum(ncorr_tok) / len(ncorr_tok)) < 1e-9, "per-token mean NLL of the correct continuation")
    # crafted tie items: identical choices -> bitwise identical NLL -> lowest index
    CHECK(its[2]["tie"] and its[2]["nll"][0] == its[2]["nll"][1] and its[2]["pred"] == 0 and not its[2]["correct"],
          "tie, answer 1 -> pred 0 (lowest index), counted wrong")
    CHECK(its[3]["tie"] and its[3]["pred"] == 0 and its[3]["correct"], "tie, answer 0 -> pred 0, counted right")
    # token accounting: context = [BOS] + enc("Question: q\nAnswer:"), continuation = enc(" choice")
    for it, src in zip(its, MCQ_ITEMS):
        CHECK(it["ctx_tokens"] == 1 + len(tokenize(f"Question: {src['question']}\nAnswer:")), f"item {it['i']}: context tokens")
        CHECK(it["tokens"] == [len(tokenize(" " + c)) for c in src["choices"]], f"item {it['i']}: continuation tokens")
    want_fwd = sum(it["ctx_tokens"] + sum(t - 1 for t in it["tokens"]) for it in its)
    CHECK(s["forwarded_tokens"] == want_fwd, f"reuse: context once + each continuation minus its last token ({s['forwarded_tokens']} vs {want_fwd})")
    print(f"    {len(its)} items: accuracy {s['accuracy']:.3f}, ties {s['ties']}, mean margin {s['mean_margin']:+.3f}, "
          f"forwarded {s['forwarded_tokens']} tokens")


def test_mcq_answer_key():
    """Answer key built from a first run's NLLs: argmin key -> accuracy 1, argmax key -> 0."""
    items = [it for it in MCQ_ITEMS if len(set(it["choices"])) == len(it["choices"])]
    path = write("mcq_key0.jsonl", "\n".join(json.dumps(dict(it, answer=0)) for it in items) + "\n")
    log = out("mcq_key0.log")
    rc, so, _ = eval_mcq(path, log=log)
    its = items_of(log)
    if not CHECK(rc == 0 and len(its) == len(items), "key run rc 0"):
        return
    best = [it["nll"].index(min(it["nll"])) for it in its]
    worst = [it["nll"].index(max(it["nll"])) for it in its]
    for key, want in ((best, 1.0), (worst, 0.0)):
        p = write("mcq_key.jsonl", "\n".join(json.dumps(dict(it, answer=k)) for it, k in zip(items, key)) + "\n")
        s = last_json(eval_mcq(p)[1])
        CHECK(s and s["accuracy"] == want and s["ties"] == 0, f"answer key -> accuracy {want} (got {s and s['accuracy']})")
    # letters format: single-letter continuations, the choices listed in the context
    s = last_json(eval_mcq(path, ["--mcq-format", "letters"], log=out("mcq_letters.log"))[1])
    lt = items_of(out("mcq_letters.log"))
    CHECK(s and s["status"] == "ok" and s["format"] == "letters", "letters format runs")
    CHECK(lt and all(it["tokens"] == [len(tokenize(" " + chr(65 + k))) for k in range(len(it["nll"]))] for it in lt),
          "letters: continuations are ' A', ' B', ...")
    CHECK(lt and lt[0]["ctx_tokens"] == 1 + len(tokenize("Question: hello?\nA. world\nB. fox\nC. dog\nD. max\nAnswer:")),
          "letters: context lists the choices")


def test_mcq_shots_reuse_limits():
    path = write("mcq.jsonl", "\n".join(json.dumps(it) for it in MCQ_ITEMS) + "\n")
    log_on, log_off = out("mcq_on.log"), out("mcq_off.log")
    a = last_json(eval_mcq(path, log=log_on)[1])
    b = last_json(eval_mcq(path, ["--mcq-reuse", "off"], log=log_off)[1])
    CHECK(a and b and b["reuse"] is False, "--mcq-reuse off runs")
    na = [it["nll"] for it in items_of(log_on)]
    nb = [it["nll"] for it in items_of(log_off)]
    worst = max(abs(x - y) for p, q in zip(na, nb) for x, y in zip(p, q)) if na and nb else 1.0
    CHECK(len(na) == len(nb) == len(MCQ_ITEMS) and worst <= 1e-9, f"reuse on == off per-choice NLL (CPU; worst |d| {worst:.2e})")
    CHECK(a and b and b["forwarded_tokens"] > a["forwarded_tokens"], "reuse forwards fewer tokens")
    log = out("mcq_shot.log")
    s = last_json(eval_mcq(path, ["--n-shot", "2"], log=log)[1])
    its = items_of(log)
    CHECK(s and s["items"] == len(MCQ_ITEMS) - 2 and s["items_total"] == len(MCQ_ITEMS) and s["n_shot"] == 2, "2-shot: 4 items scored")
    shots = "Question: hello?\nAnswer: world\n\nQuestion: What follows hello\nAnswer: world\n\n"
    CHECK(its and its[0]["line"] == 3 and its[0]["ctx_tokens"] == 1 + len(tokenize(shots + "Question: Pick one\nAnswer:")),
          "2-shot: first scored item is line 3, shots prefix the context")
    s = last_json(eval_mcq(path, ["--max-items", "3"])[1])
    CHECK(s and s["items"] == 3, "--max-items 3")
    s = last_json(eval_mcq(path, ["--n-shot", "1", "--max-items", "2"], log=out("mcq_sm.log"))[1])
    CHECK(s and s["items"] == 2 and [it["line"] for it in items_of(out("mcq_sm.log"))] == [2, 3], "--n-shot 1 --max-items 2: lines 2, 3")
    x = last_json(eval_mcq(path)[1])
    y = last_json(eval_mcq(path)[1])
    keys = ("items", "correct", "accuracy", "ties", "mean_nll_correct", "mean_margin", "confusion")
    CHECK(x and y and {k: x[k] for k in keys} == {k: y[k] for k in keys}, "mcq deterministic across runs")


def usage(args, needle, where):
    rc, so, se = run([ARGS.nemo] + args)
    s = last_json(so)
    ok = CHECK(rc == 2 and s and s.get("status") == "usage_error", f"{where}: rc 2 usage_error (got {rc}, {s and s.get('status')})")
    if ok:
        CHECK(needle in s.get("error", ""), f"{where}: error mentions '{needle}' ({s.get('error')})")
    return s


def runtime_error(args, needle, where):
    log = out("rterr.jsonl")
    rc, so, se = run([ARGS.nemo] + args + ["--log-file", log])
    s = last_json(so)
    if CHECK(rc == 1 and s and s.get("status") == "error" and s.get("cmd") == "eval", f"{where}: rc 1 error (got {rc}; {so[-200:]})"):
        CHECK(needle in s.get("error", ""), f"{where}: error mentions '{needle}' ({s.get('error')})")
        CHECK(not any(e["ev"] == "init" for e in read_log(log)), f"{where}: rejected before the model loads")


def test_errors():
    corpus = write("corpus.txt", CORPUS)
    mcq = write("mcq.jsonl", json.dumps(MCQ_ITEMS[0]) + "\n")
    w = ["eval", "--weights-dir", cpu_model()]
    s = usage(w + ["--corpus", corpus, "--mcq", mcq], "exclusive", "corpus + mcq")
    CHECK(s and s.get("cmd") == "eval", "usage error summary: cmd eval")
    usage(w, "--corpus", "neither corpus nor mcq")
    usage(w + ["--corpus", corpus, "--ctx-len", "1"], "--ctx-len", "ctx-len 1")
    usage(w + ["--corpus", corpus, "--ctx-len", "x"], "--ctx-len", "ctx-len not a number")
    usage(w + ["--corpus", corpus, "--stride", "0"], "--stride", "stride 0")
    usage(w + ["--corpus", corpus, "--ctx-len", "64", "--stride", "65"], "--stride", "stride > ctx-len")
    usage(w + ["--corpus", corpus, "--ctx-len", "300", "--ctx", "256"], "--ctx", "ctx-len > --ctx")
    usage(w + ["--corpus", corpus, "--max-windows", "-1"], "--max-windows", "max-windows < 0")
    usage(w + ["--corpus", corpus, "--n-shot", "1"], "--mcq", "mcq flag with --corpus")
    usage(w + ["--mcq", mcq, "--ctx-len", "64"], "--corpus", "ppl flag with --mcq")
    usage(w + ["--mcq", mcq, "--mcq-format", "mmlu"], "--mcq-format", "bad --mcq-format")
    usage(w + ["--mcq", mcq, "--mcq-reuse", "maybe"], "--mcq-reuse", "bad --mcq-reuse")
    usage(w + ["--mcq", mcq, "--max-items", "-2"], "--max-items", "max-items < 0")
    usage(w + ["--corpus", corpus, "--image", corpus], "--image", "--image with eval")
    usage(w + ["--corpus", corpus, "--spec", "mtp"], "speculative", "--spec with eval")
    usage(["bench", "--weights-dir", cpu_model(), "--corpus", corpus], "eval option", "--corpus on bench")
    usage(["chat", "--weights-dir", cpu_model(), "--ctx-len", "64"], "eval option", "--ctx-len on chat")
    usage(["bench", "--weights-dir", cpu_model(), "--json"], "--json", "--json on bench")
    usage(w + ["--corpus", corpus, "--out", "x"], "--out", "--out on eval")
    runtime_error(w + ["--corpus", out("does_not_exist.txt")], "cannot read", "missing corpus")
    runtime_error(w + ["--corpus", write("empty.txt", "")], "empty", "empty corpus")
    runtime_error(w + ["--mcq", out("nope.jsonl")], "cannot read", "missing mcq file")
    runtime_error(w + ["--mcq", write("blank.jsonl", "\n\n")], "no items", "mcq file without items")
    runtime_error(w + ["--mcq", write("bad.jsonl", json.dumps(MCQ_ITEMS[0]) + "\n{\"question\": 1}\n")], "bad.jsonl:2", "malformed mcq line")
    runtime_error(w + ["--mcq", mcq, "--n-shot", "1"], "n-shot", "n-shot leaves no items")
    runtime_error(w + ["--corpus", corpus, "--tekken", out("no_tekken.json")], "tekken", "missing tokenizer")
    runtime_error(w + ["--corpus", write("big_ctx.txt", CORPUS * 30), "--ctx-len", str(1 << 40)], "max_seq_len",
                  "--ctx-len beyond the model's max_seq_len, refused before any KV is reserved")
    runtime_error(w + ["--mcq", write("long.jsonl", json.dumps({"question": "q " * 200, "choices": ["a", "b"], "answer": 0}) + "\n"),
                       "--ctx", "64"], "--ctx", "mcq item longer than --ctx")
    rc, so, se = run([ARGS.nemo, "eval", "--weights-dir", "/nonexistent/nemo-weights", "--corpus", corpus, "--json"])
    s = last_json(so)
    CHECK(rc == 1 and s and s["status"] == "error" and "does not exist" in s.get("error", ""), "missing weights dir: rc 1")
    rc, so, _ = run([ARGS.nemo, "help"])
    CHECK(rc == 0 and "nemo eval" in so and "--corpus" in so and "--mcq" in so, "help documents eval")


def test_human_output():
    corpus = write("corpus.txt", CORPUS)
    rc, so, se = eval_ppl(cpu_model(), corpus, ["--ctx-len", "100"], json_only=False)
    lines = [l for l in so.splitlines() if l.strip()]
    s = last_json(so)
    CHECK(rc == 0 and s and s["status"] == "ok", "human ppl: rc 0, summary last")
    CHECK(sum(l.startswith("[ppl] window") for l in lines) == s["windows"], "one [ppl] line per window")
    CHECK(any(l.startswith("eval: ppl ") for l in lines), "final eval: ppl line")
    path = write("mcq.jsonl", "\n".join(json.dumps(it) for it in MCQ_ITEMS) + "\n")
    rc, so, se = run([ARGS.nemo, "eval", "--weights-dir", cpu_model(), "--mcq", path] + SMALL)
    lines = [l for l in so.splitlines() if l.strip()]
    CHECK(rc == 0 and sum(l.startswith("[mcq] item") for l in lines) == len(MCQ_ITEMS), "one [mcq] line per item")
    CHECK(any(l.startswith("eval: accuracy ") for l in lines) and last_json(so)["status"] == "ok", "final eval: accuracy line")
    # --log-level warn: quiet log, same results
    log = out("warn.jsonl")
    rc, so, se = eval_ppl(cpu_model(), corpus, ["--ctx-len", "100", "--log-level", "warn"], log=log)
    evs = read_log(log)
    s = last_json(so)
    CHECK(rc == 0 and s and s["status"] == "ok" and not any(e["lvl"] == "info" and e["ev"] != "log_open" for e in evs),
          "--log-level warn: no info events in the log (summary on stdout)")
    CHECK(se.strip() == "", f"--log-level warn: nothing on stderr ({se[-200:]})")


def test_sigint():
    big = write("big.txt", CORPUS * 40)
    p = subprocess.Popen([ARGS.nemo, "eval", "--weights-dir", cpu_model(), "--corpus", big, "--ctx-len", "128", "--json"] + SMALL,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    time.sleep(1.5)
    p.send_signal(signal.SIGINT)
    so, se = p.communicate(timeout=120)
    s = last_json(so)
    CHECK(p.returncode == 130 and s and s["status"] == "interrupted", f"SIGINT: rc 130 interrupted (got {p.returncode}, {s and s.get('status')})")
    if s:
        CHECK(0 < s["windows"] < s["windows_planned"] and math.isfinite(s["ppl"]) and s["tokens_scored"] > 0,
              f"SIGINT: partial result ({s['windows']}/{s['windows_planned']} windows, ppl {s['ppl']})")
        print(f"    interrupted after {s['windows']}/{s['windows_planned']} windows, partial ppl {s['ppl']:.3f}")


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WRAP = os.path.join(ROOT, "tools", "eval_quality.sh")


def test_wrapper():
    """tools/eval_quality.sh: dry run, refusal, and a synthetic (--no-lock, CPU) run with --compare + gates."""
    missing = out("no_weights_here")
    # dry run against a present (synthetic) checkpoint: the real-run command lines, nothing executed
    rc, so, se = run(["bash", WRAP, "--weights-dir", cpu_model(), "--nemo", ARGS.nemo, "--mcq", "--compare", "--dry-run",
                      "--out", out("wrap_dry")])
    cmds = [l for l in so.splitlines() if " eval " in l]
    CHECK(rc == 0 and len(cmds) == 4, f"dry run: rc 0, 4 commands (got rc {rc}, {len(cmds)}; {se[-200:]})")
    CHECK(all("realrun_lock.sh" in c and "--backend metal" in c and "--json" in c and "--arena-warm-file" in c and
              "build/eval-runs/arena-warm.bin" in c for c in cmds), "dry run: locked, metal, --json, worktree-local arena snapshot")
    CHECK(sum("tools/eval_data/corpus_en.txt" in c and "--ctx-len 2048" in c for c in cmds) == 2, "dry run: ppl on corpus_en.txt, ctx-len 2048")
    CHECK(sum("tools/eval_data/mcq_sample.jsonl" in c for c in cmds) == 2, "dry run: mcq on mcq_sample.jsonl")
    CHECK(sum("--dense bf16" in c for c in cmds) == 2, "dry run: --compare adds the --dense bf16 runs")
    CHECK(not os.path.exists(out("wrap_dry")), "dry run: nothing created")
    rc, so, se = run(["bash", WRAP, "--weights-dir", missing, "--nemo", ARGS.nemo, "--dry-run"])
    CHECK(rc == 2 and " eval " in so and "refusing" in se, f"dry run, weights missing: commands printed, then refused rc 2 (rc {rc})")
    rc, so, se = run(["bash", WRAP, "--weights-dir", missing, "--nemo", ARGS.nemo, "--out", out("wrap_missing")])
    CHECK(rc == 2 and "refusing" in se and not os.path.exists(out("wrap_missing")), f"weights missing: refused rc 2, nothing run (rc {rc})")
    for bad in (["--backend", "gpu"], ["--variant", "bad name=--dense bf16"], ["--no-ppl"], ["--gate", "-1"], ["--bogus"]):
        rc, so, se = run(["bash", WRAP, "--weights-dir", cpu_model(), "--nemo", ARGS.nemo, "--dry-run"] + bad)
        CHECK(rc == 2, f"usage {bad}: rc 2 (got {rc})")
    # synthetic run: CPU, no lock, the test corpus, the shipped MCQ sample, --compare
    corpus = write("corpus.txt", CORPUS)
    res = out("wrap_run")
    common = ["bash", WRAP, "--weights-dir", cpu_model(), "--nemo", ARGS.nemo, "--backend", "cpu", "--ctx-len", "128", "--corpus", corpus,
              "--no-lock", "--arena-file", out("wrap_arena.bin")]
    rc, so, se = run(common + ["--mcq", "--compare", "--out", res, "--", "--arena-mb", "16", "--chunk", "16"])
    CHECK(rc == 0, f"synthetic wrapper run rc 0 (got {rc}; {se[-400:]})")
    sums = {}
    for f in ("ppl_base", "ppl_bf16", "mcq_base", "mcq_bf16"):
        p = os.path.join(res, f + ".json")
        CHECK(os.path.exists(p) and os.path.exists(os.path.join(res, f + ".jsonl")), f"wrapper wrote {f}.json + .jsonl")
        if os.path.exists(p):
            with open(p) as fh:
                sums[f] = json.load(fh)
    CHECK(sums.get("ppl_bf16", {}).get("config", {}).get("dense") == "bf16" and sums.get("ppl_base", {}).get("config", {}).get("dense") == "int8",
          "base = int8 defaults, bf16 = --dense bf16")
    CHECK(sums.get("mcq_base", {}).get("items") == 12, "the shipped MCQ sample has 12 items")
    CHECK(os.path.exists(out("wrap_arena.bin")), "arena snapshot written to the wrapper's path")
    CHECK("perplexity:" in so and "multiple choice:" in so and "\nbase " in so and "\nbf16 " in so, "delta tables printed")
    CHECK("gate: base mean NLL vs bf16 (--compare)" in so and "report only" in so, "compare without --gate: report only")
    # gates
    base = os.path.join(res, "ppl_base.json")
    rc, so, se = run(common + ["--baseline", base, "--gate", "0", "--out", out("wrap_gate_ok"), "--", "--arena-mb", "16", "--chunk", "16"])
    CHECK(rc == 0 and "-> ok" in so, f"rerun vs its own baseline, gate 0: ok (rc {rc}; {so[-300:]})")
    with open(base) as fh:
        b = json.load(fh)
    better = dict(b, mean_nll=b["mean_nll"] * 0.9)
    p_better = write("baseline_better.json", json.dumps(better))
    rc, so, se = run(common + ["--baseline", p_better, "--gate", "0.01", "--out", out("wrap_gate_fail"), "--", "--arena-mb", "16", "--chunk", "16"])
    CHECK(rc == 3 and "FAIL" in so, f"10% worse than the baseline, gate 1%: exit 3 (rc {rc})")
    p_other = write("baseline_other.json", json.dumps(dict(b, ctx_len=256)))
    rc, so, se = run(common + ["--baseline", p_other, "--out", out("wrap_gate_inc"), "--", "--arena-mb", "16", "--chunk", "16"])
    CHECK(rc == 4 and "not comparable" in so, f"baseline with another ctx-len: exit 4 (rc {rc})")
    print(f"    wrapper: dry run 4 commands, refusal, synthetic --compare run, gates ok / fail(3) / incomparable(4)")


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemo", required=True)
    ap.add_argument("--tok-cli", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--tag", default="opt")
    ap.add_argument("--quick", action="store_true")
    ARGS = ap.parse_args()
    ARGS.nemo = os.path.abspath(ARGS.nemo)
    tests = [
        ("ppl: summary shape, identities, token/byte counts", test_ppl_basic),
        ("ppl: == bench decode-path oracle (1 / n / sliding windows)", test_ppl_oracle),
        ("ppl: window / stride / max-windows math", test_ppl_windows),
        ("ppl: deterministic, chunk-invariant, no sampling", test_ppl_deterministic),
        ("ppl: quant variants (--dense bf16, --lm-head bf16, ...)", test_ppl_quant_variants),
        ("mcq: scoring, ties, confusion, token accounting", test_mcq_basic),
        ("mcq: answer keys from NLLs, letters format", test_mcq_answer_key),
        ("mcq: reuse on/off, n-shot, max-items, determinism", test_mcq_shots_reuse_limits),
        ("errors: usage / runtime guardrails", test_errors),
        ("human output, --log-level warn", test_human_output),
    ]
    if not ARGS.quick:
        tests += [
            ("SIGINT: interrupted with a partial result", test_sigint),
            ("tools/eval_quality.sh: dry run, refusal, synthetic run, gates", test_wrapper),
            ("metal: CPU vs Metal ppl + mcq", test_metal),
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
