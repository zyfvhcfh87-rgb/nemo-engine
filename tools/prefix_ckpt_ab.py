#!/usr/bin/env python3
"""prefix_ckpt_ab.py -- replay the live log's prefix-reuse misses against a RUNNING `nemo serve`
(perf-prefix-ckpt, docs/reports/REPORT-perf-prefix-ckpt.md). Python stdlib only; it never starts
a server and never touches weights: point it at a server the caller started (real weights: under
tools/realrun_lock.sh, `--spec off` or `--spec auto`, once with `--prefix-checkpoints 0` and once with
N > 0).

Steps (greedy, temperature 0, fixed seed; one conversation slot):
  cold   chat [system S, user U1]                         -> full prefill (path c)
  tail2  completions P1[:-2] + [x] + P1[-2:]              -> common = |P1| - 2 (the req5 -> req6 case)
  head   chat [system S, user U2] (a new task)            -> common = the system head (req5/7/32 case)
  mid    chat [system S, user U2 cut mid-way + other text] -> divergence inside the last message
Each step prints one JSON line: step, prompt_tokens, cached_tokens, prefix_path, ttft_ms,
prefill_tok_s, token_ids (the greedy reply). --compare FILE (a previous run's output) adds
`same_ids` per step: with bitwise-equal prefill logits the greedy replies are identical.

usage: prefix_ckpt_ab.py --port N [--system-words 15000 | --system-file F] [--max-tokens 16]
                         [--compare base.jsonl] [--admin-token T]
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request

WORDS = ("the of and to in is for on with as by at from that this be are was it an or not have has use "
         "tool file path read write list call return value error check test build run model token cache "
         "prefix state layer server request reply system user message assistant json schema field type").split()


def system_text(n_words, seed=7):
    s, out = seed, []
    for _ in range(n_words):
        s = (s * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        out.append(WORDS[(s >> 33) % len(WORDS)])
    return "You are a coding agent. " + " ".join(out)


def post(port, path, body, token=None, timeout=3600):
    h = {"content-type": "application/json"}
    if token:
        h["x-nemo-admin"] = token
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), method="POST", headers=h)
    t0 = time.time()
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read()), time.time() - t0
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null"), time.time() - t0


def record(step, code, j, wall):
    if code != 200:
        return {"step": step, "status": code, "error": j}
    u, x = j["usage"], j.get("x_nemo", {})
    return {"step": step, "status": code, "prompt_tokens": u["prompt_tokens"],
            "cached_tokens": u.get("prompt_tokens_details", {}).get("cached_tokens"),
            "prefix_path": x.get("prefix_path"), "ttft_ms": x.get("ttft_ms"), "prefill_tok_s": x.get("prefill_tok_s"),
            "wall_s": round(wall, 3), "token_ids": j["choices"][0].get("token_ids"),
            "_prompt_ids": j.get("prompt_token_ids")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--system-words", type=int, default=15000, help="~1.3 tokens/word: 15000 ~ the live 19.8K head")
    ap.add_argument("--system-file", default="")
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--compare", default="")
    ap.add_argument("--admin-token", default="")
    a = ap.parse_args()
    S = open(a.system_file, encoding="utf-8").read() if a.system_file else system_text(a.system_words)
    U1 = "Read src/core/model.cpp and list every function that touches the GDP state, with one line each."
    U2 = "Write a unit test for the tokenizer that round-trips every special token through encode and decode."
    gen = {"temperature": 0, "seed": 1, "max_tokens": a.max_tokens, "return_token_ids": True}
    if a.admin_token:   # a clean slot: the first step is cold on both runs
        post(a.port, "/admin/reset-cache", {}, a.admin_token)
    rows = []

    def chat(step, user):
        code, j, wall = post(a.port, "/v1/chat/completions",
                             dict(gen, messages=[{"role": "system", "content": S}, {"role": "user", "content": user}]))
        rows.append(record(step, code, j, wall))
        return rows[-1]

    r1 = chat("cold", U1)
    p1 = r1.get("_prompt_ids") or []
    if len(p1) >= 3:
        x = next((t for t in p1[1:] if t != p1[-2]), p1[-2])
        code, j, wall = post(a.port, "/v1/completions", dict(gen, prompt=p1[:-2] + [x] + p1[-2:]))
        rows.append(record("tail2", code, j, wall))
    chat("head", U2)
    chat("mid", U2[: len(U2) // 2] + " and then explain why the cache was reset.")
    base = {}
    if a.compare:
        with open(a.compare, encoding="utf-8") as f:
            for l in f:
                if l.strip().startswith("{"):
                    r = json.loads(l)
                    if "step" in r:
                        base[r["step"]] = r
    ok = True
    for r in rows:
        r.pop("_prompt_ids", None)
        if r["step"] in base:
            r["same_ids"] = r.get("token_ids") == base[r["step"]].get("token_ids")
            ok = ok and r["same_ids"]
        ok = ok and r["status"] == 200
        print(json.dumps(r), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
