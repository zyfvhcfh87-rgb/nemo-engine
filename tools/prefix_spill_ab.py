#!/usr/bin/env python3
"""prefix_spill_ab.py -- replay the live log's req25 -> req26 case (a short side request between two
turns of a long conversation on `model.slots: 1`) against a RUNNING `nemo serve`
(perf2-prefix-spill, docs/reports/REPORT-perf2-prefix-spill.md). Python stdlib only; it never
starts a server and never touches weights: point it at a server the caller started (real weights:
under tools/realrun_lock.sh, `--spec off --slots 1`, once with `--prefix-spill off` and once with
`--prefix-spill on --prefix-spill-file <scratch>/bank.bin`).

Steps (greedy, temperature 0, fixed seed):
  main1  chat [system S, user U1]                                 -> cold (path c)
  side1  chat [user "title for: U1"] (a client's title call)      -> resets the only slot
  main2  chat [S, U1, assistant R1, user U2]                      -> off: path c (full re-prefill)
                                                                     on:  restored, path a|b
  side2  chat [user "summarize: U2"]
  main3  chat [S, U1, R1, U2, R2, user U3]                        -> on: restored again, path a|b
Each step prints one JSON line: step, prompt_tokens, prompt_sha (of the prompt ids), cached_tokens,
prefix_path, ttft_ms, prefill_tok_s, wall_s, token_ids (the greedy reply).

--no-side skips side1 / side2: the uninterrupted conversation, the bitwise REFERENCE. (A spill-off
run WITH the side requests is not one: on one slot the side request's turn record replaces the main
one, so main2 / main3 lose the reasoning splice and are re-encoded verbatim -- a different prompt.
With spill on, the spilled record keeps serving the splice, as with --slots 2.)
--compare FILE (the reference run's output) adds `same_prompt` and `same_ids` per common step: the
restored state is bitwise the dropped one, so prompts and greedy replies are identical.
--expect-spill fails the run unless main2 / main3 reuse at least the previous main turn's prompt
(cached_tokens >= its prompt_tokens) on path a or b. With --admin-token the script resets the cache
(and the spill bank) first, and with --log-tail prints the prefix_spill events at the end.

usage: prefix_spill_ab.py --port N [--system-words 60000 | --system-file F] [--max-tokens 512]
                          [--reasoning-effort low|high|max] [--no-side] [--compare ref.jsonl]
                          [--expect-spill] [--admin-token T] [--log-tail]

Real weights with the live server defaults (`reasoning.default: high`, separate): the
reasoning model spends part of the completion on reasoning; give it enough `--max-tokens`
for a non-empty visible answer (512 at `low` worked in the perf2 A/B) and keep the effort
consistent. A reply with empty content re-sends an empty assistant message, breaks the
splice chain and makes the next turn a path-`c` reset even with the feature on.
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request

WORDS = ("the of and to in is for on with as by at from that this be are was it an or not have has use "
         "tool file path read write list call return value error check test build run model token cache "
         "prefix state layer server request reply system user message assistant json schema field type").split()


def system_text(n_words, seed=11):
    s, out = seed, []
    for _ in range(n_words):
        s = (s * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        out.append(WORDS[(s >> 33) % len(WORDS)])
    return "You are a coding agent. " + " ".join(out)


def call(port, method, path, body=None, token=None, timeout=7200):
    h = {"content-type": "application/json"}
    if token:
        h["x-nemo-admin"] = token
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method, headers=h)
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
            "prompt_sha": hashlib.sha256(json.dumps(j.get("prompt_token_ids")).encode()).hexdigest()[:16]
            if j.get("prompt_token_ids") is not None else None,
            "_content": j["choices"][0]["message"].get("content") or ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--system-words", type=int, default=60000, help="~1.3 tokens/word: 60000 ~ an 80K-token head")
    ap.add_argument("--system-file", default="")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--no-side", action="store_true")
    ap.add_argument("--compare", default="")
    ap.add_argument("--expect-spill", action="store_true")
    ap.add_argument("--admin-token", default="")
    ap.add_argument("--log-tail", action="store_true")
    a = ap.parse_args()
    S = open(a.system_file, encoding="utf-8").read() if a.system_file else system_text(a.system_words)
    U1 = "Read src/core/model.cpp and list every function that touches the GDP state, with one line each."
    U2 = "Now explain which of those functions run on the GPU and which on the host."
    U3 = "Finally, suggest one unit test for the host-side ones."
    gen = {"temperature": 0, "seed": 1, "max_tokens": a.max_tokens, "return_token_ids": True}
    if a.reasoning_effort:
        gen["reasoning_effort"] = a.reasoning_effort
    if a.admin_token:   # a clean slot (and, with the feature on, an empty bank): main1 is cold on both runs
        call(a.port, "POST", "/admin/reset-cache", {}, a.admin_token)
    rows = []

    def chat(step, messages):
        code, j, wall = call(a.port, "POST", "/v1/chat/completions", dict(gen, messages=messages))
        rows.append(record(step, code, j, wall))
        return rows[-1]

    conv = [{"role": "system", "content": S}, {"role": "user", "content": U1}]
    r1 = chat("main1", conv)
    if not a.no_side:
        chat("side1", [{"role": "user", "content": "Write a title of at most six words for this request: " + U1}])
    conv += [{"role": "assistant", "content": r1.get("_content", "")}, {"role": "user", "content": U2}]
    r2 = chat("main2", conv)
    if not a.no_side:
        chat("side2", [{"role": "user", "content": "Summarize this request in one line: " + U2}])
    conv += [{"role": "assistant", "content": r2.get("_content", "")}, {"role": "user", "content": U3}]
    chat("main3", conv)
    base = {}
    if a.compare:
        with open(a.compare, encoding="utf-8") as f:
            for l in f:
                if l.strip().startswith("{"):
                    r = json.loads(l)
                    if "step" in r:
                        base[r["step"]] = r
    ok = True
    by = {r["step"]: r for r in rows}
    for r in rows:
        r.pop("_content", None)
        if r["step"] in base:
            r["same_prompt"] = r.get("prompt_sha") == base[r["step"]].get("prompt_sha")
            r["same_ids"] = r.get("token_ids") == base[r["step"]].get("token_ids")
            ok = ok and r["same_ids"] and r["same_prompt"]
        ok = ok and r["status"] == 200
        if a.expect_spill and r["step"] in ("main2", "main3") and r["status"] == 200:
            prev = by["main1" if r["step"] == "main2" else "main2"]
            r["spill_reused"] = r["prefix_path"] in ("a", "b") and (r["cached_tokens"] or 0) >= prev.get("prompt_tokens", 1 << 62)
            ok = ok and r["spill_reused"]
        print(json.dumps(r), flush=True)
    if a.admin_token and a.log_tail:
        code, lg, _ = call(a.port, "GET", "/admin/logs?tail=2000", None, a.admin_token)
        if code == 200:
            for l in lg.get("lines", []):
                if l.get("ev") == "prefix_spill":
                    print(json.dumps({"prefix_spill": l}), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
