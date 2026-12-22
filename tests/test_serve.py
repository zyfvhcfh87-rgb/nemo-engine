#!/usr/bin/env python3
"""End-to-end tests for `nemo serve` (docs/design-gui-app.md P1 + P2): the OpenAI-compatible API,
the Anthropic-compatible API (/v1/messages, /v1/messages/count_tokens), tool calling on both, the
admin API, the HTTP layer and the process lifecycle.

SYNTHETIC model only (written by build/diag_synth into the scratch dir); nothing here opens
weights/** or ~/Downloads/**. Python stdlib only (urllib / http.client / socket).

usage: test_serve.py --nemo BUILD/nemo --model DIR --scratch DIR [--tag NAME]
"""
import argparse
import hashlib
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

G = {"checks": 0, "failed": 0}
ARGS = None
TOKEN = "test-admin-token-0123456789"
SMALL = ["--ctx", "256", "--arena-mb", "1", "--chunk", "16"]


def CHECK(cond, what):
    G["checks"] += 1
    if not cond:
        G["failed"] += 1
        print(f"    CHECK FAILED: {what}", flush=True)
    return bool(cond)


def out(name):
    return os.path.join(ARGS.scratch, f"{ARGS.tag}_{name}")


LOCK_SEQ = [0]


def env_base(extra=None):
    """The child environment. P4: every server gets its own server.lock and dev lockdir under the
    scratch dir (never ~/Library/Application Support/NemoEngine or ~/nemo-engine/.realrun.lockdir);
    tests of the locks pass the same paths explicitly."""
    e = dict(os.environ)
    e.setdefault("ASAN_OPTIONS", "abort_on_error=1:detect_leaks=0")
    e.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
    e.pop("NEMO_API_KEY", None)
    e.pop("NEMO_ADMIN_TOKEN", None)
    LOCK_SEQ[0] += 1
    e["NEMO_LOCK_FILE"] = out(f"server{LOCK_SEQ[0]}.lock")
    e["NEMO_DEV_LOCK_DIR"] = out(f"devlock{LOCK_SEQ[0]}.lockdir")
    # Keep default cache paths (~/.cache/nemo-engine) inside the scratch tree so a test run
    # never touches the user's live prefix/persist/arena-warm files.
    home = out("home")
    os.makedirs(home, exist_ok=True)
    e["HOME"] = home
    # perf2-pressure-guard: idle.on_memory_pressure is on by default; pin the sampled level so a
    # real critical level on the test machine never unloads a server under an unrelated test
    # (t_pressure drives it through a file)
    e.setdefault("NEMO_TEST_MEM_PRESSURE", "normal")
    if extra:
        e.update(extra)
    return e


class Server:
    """One `nemo serve` process on an ephemeral port (--port 0; the port comes from the
    {"ev":"listening"} stdout line)."""

    def __init__(self, name, extra=(), env=None, admin=True, ctx=None, wait_ready=True):
        self.log = out(name + ".jsonl")
        args = ["--ctx", str(ctx), "--arena-mb", "1", "--chunk", "16"] if ctx else SMALL
        # Synthetic fixtures predate the perf2 serve defaults (arena auto-max, prefix checkpoints 4,
        # prefix spill + persist on). Pin the synthetic server to the old, small, isolated setup;
        # feature tests pass their own flags in `extra` (later flags win).
        isolate = ["--prefix-checkpoints", "0", "--prefix-persist", "off", "--prefix-spill", "off"]
        self.cmd = [ARGS.nemo, "serve", "--weights-dir", ARGS.model, "--backend", "cpu", *args,
                    "--port", "0", "--arena-warm", "off", *isolate, "--log-file", self.log, *extra]
        e = env_base(env)
        if admin:
            e["NEMO_ADMIN_TOKEN"] = TOKEN
        self.env = e
        self.p = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                  encoding="utf-8", errors="replace", env=e)
        self.lines, self.err = [], []
        self._t1 = threading.Thread(target=self._pump, args=(self.p.stdout, self.lines), daemon=True)
        self._t2 = threading.Thread(target=self._pump, args=(self.p.stderr, self.err), daemon=True)
        self._t1.start()
        self._t2.start()
        self.port = None
        t0 = time.time()
        while time.time() - t0 < 60 and self.port is None and self.p.poll() is None:
            for l in list(self.lines):
                try:
                    j = json.loads(l)
                except ValueError:
                    continue
                if j.get("ev") == "listening":
                    self.port = j["port"]
                    self.listen = j
            time.sleep(0.01)
        if self.port is None:
            raise RuntimeError(f"server did not start: rc={self.p.poll()} out={self.lines} err={self.err[-5:]}")
        if wait_ready:
            self.wait_state("ready")

    @staticmethod
    def _pump(f, sink):
        for l in f:
            sink.append(l.rstrip("\n"))

    def wait_state(self, want, timeout=60):
        t0 = time.time()
        st = None
        while time.time() - t0 < timeout:
            code, _, body = req(self.port, "GET", "/health")
            if code == 200:
                st = json.loads(body)["state"]
                if st == want:
                    return True
            time.sleep(0.02)
        CHECK(False, f"server state {want} (last {st})")
        return False

    def stop(self, sig=signal.SIGTERM, timeout=60):
        if self.p.poll() is None:
            self.p.send_signal(sig)
        try:
            rc = self.p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.p.kill()
            rc = self.p.wait()
            CHECK(False, f"server exited within {timeout} s")
        self._t1.join(5)
        self._t2.join(5)
        return rc

    def summary(self):
        ls = [l for l in self.lines if l.strip()]
        return json.loads(ls[-1]) if ls else None

    def log_events(self):
        with open(self.log, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]


def req(port, method, path, body=None, headers=None, raw=None, timeout=120):
    h = {"content-type": "application/json"} if (body is not None or raw is not None) else {}
    h.update(headers or {})
    data = json.dumps(body).encode() if body is not None else raw
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()


def jreq(port, method, path, body=None, headers=None, raw=None, timeout=120):
    code, h, b = req(port, method, path, body, headers, raw, timeout)
    try:
        j = json.loads(b) if b else None
    except ValueError:
        j = None
    return code, h, j


def admin(port, method, path, body=None, raw=None):
    return jreq(port, method, path, body, {"x-nemo-admin": TOKEN}, raw)


def sse_frames(body):
    """data payloads (str) and comments of an SSE body."""
    frames = []
    for block in body.decode("utf-8").split("\n\n"):
        if not block.strip():
            continue
        data = [l[6:] for l in block.split("\n") if l.startswith("data: ")]
        if data:
            frames.append("\n".join(data))
    return frames


def chat_body(text="hello world", **kw):
    b = {"model": "nemochonk-nano", "messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 12}
    b.update(kw)
    return b


def msg_body(text="hello world", **kw):
    b = {"model": "claude-sonnet-4-5", "max_tokens": 12, "messages": [{"role": "user", "content": text}], "temperature": 0}
    b.update(kw)
    return b


ANTH = {"anthropic-version": "2023-06-01", "anthropic-beta": "interleaved-thinking-2025-05-14,fine-grained-tool-streaming-2025-05-14"}
READ = {"type": "function", "function": {"name": "read_file", "description": "Read a file",
                                         "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                                                        "required": ["path"]}}}
READ_A = {"name": "read_file", "description": "Read a file",
          "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}


def sse_events(body):
    """(event, data) pairs of an Anthropic SSE body (data parsed as JSON)."""
    evs = []
    for block in body.decode("utf-8").split("\n\n"):
        if not block.strip():
            continue
        ev, data = None, []
        for l in block.split("\n"):
            if l.startswith("event: "):
                ev = l[7:]
            elif l.startswith("data: "):
                data.append(l[6:])
        evs.append((ev, json.loads("\n".join(data)) if data else None))
    return evs


def stream_blocks(evs):
    """Content blocks of an Anthropic stream as a client assembles them + whether nesting / indices are right."""
    blocks, open_idx, ok = [], None, True
    for e, d in evs:
        if e == "content_block_start":
            ok = ok and open_idx is None and d["index"] == len(blocks)
            open_idx = d["index"]
            blocks.append(dict(d["content_block"]))
            if blocks[-1]["type"] == "tool_use":
                blocks[-1]["partial"] = ""
        elif e == "content_block_delta":
            ok = ok and d["index"] == open_idx
            b, dl = blocks[open_idx], d["delta"]
            if dl["type"] == "text_delta":
                b["text"] += dl["text"]
            elif dl["type"] == "thinking_delta":
                b["thinking"] += dl["thinking"]
            elif dl["type"] == "signature_delta":
                b["signature"] = dl["signature"]
            elif dl["type"] == "input_json_delta":
                b["partial"] += dl["partial_json"]
        elif e == "content_block_stop":
            ok = ok and d["index"] == open_idx
            open_idx = None
    return blocks, ok and open_idx is None


def anth_error(j, h, etype, status_code, code):
    """The Anthropic error shape with the response's request id."""
    return (code == status_code and isinstance(j, dict) and j.get("type") == "error" and j["error"]["type"] == etype
            and isinstance(j["error"].get("message"), str) and j.get("request_id") == h.get("x-request-id"))


def request_event(S, rid):
    code, _, lg = admin(S.port, "GET", "/admin/logs?tail=300")
    evs = [l for l in lg["lines"] if l.get("ev") == "request" and l.get("id") == rid]
    return evs[-1] if evs else None


def raw_http(port, data, timeout=20, read_until_close=True):
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    s.sendall(data)
    chunks = []
    try:
        while True:
            c = s.recv(65536)
            if not c:
                break
            chunks.append(c)
            if not read_until_close:
                break
    except socket.timeout:
        pass
    s.close()
    return b"".join(chunks)


# =====================================================================================
def t_basic(S):
    code, h, j = jreq(S.port, "GET", "/health")
    CHECK(code == 200 and j == {"status": "ok", "state": "ready"}, f"/health {code} {j}")
    CHECK("x-request-id" in h and h["x-request-id"].startswith("req_"), "x-request-id on every response")
    code, h, b = req(S.port, "HEAD", "/api/hello")
    CHECK(code == 200 and b == b"", f"HEAD /api/hello -> {code}")
    code, h, j = jreq(S.port, "GET", "/v1/models")
    CHECK(code == 200 and j["object"] == "list" and j["first_id"] == "nemochonk-nano", f"/v1/models {code}")
    ids = [m["id"] for m in j["data"]]
    CHECK(ids == ["nemochonk-nano", "mistral-5-nano", "nemo"], f"model ids {ids}")
    CHECK(all(m["context_window"] == 256 and m["owned_by"] == "nemo-engine" and m["object"] == "model" for m in j["data"]),
          "model objects carry the loaded context")
    code, _, j = jreq(S.port, "GET", "/v1/models/gpt-4o")
    CHECK(code == 200 and j["id"] == "gpt-4o", "any model name accepted (accept_any_model_name)")
    code, _, j = jreq(S.port, "GET", "/v1/nope")
    CHECK(code == 404 and j["error"]["code"] == "not_found" and j["error"]["type"] == "invalid_request_error",
          f"unknown route 404 in the OpenAI error shape: {code} {j}")
    code, _, j = jreq(S.port, "GET", "/v1/embeddings")
    CHECK(code == 404, "embeddings 404")
    code, _, j = jreq(S.port, "GET", "/v1/chat/completions")
    CHECK(code == 405, f"GET on a POST route -> 405 ({code})")


def t_chat(S):
    code, h, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body(top_k=5, user="u", frequency_penalty=0.1))
    CHECK(code == 200, f"chat 200 ({code} {j})")
    if code != 200:
        return
    CHECK(j["object"] == "chat.completion" and j["id"].startswith("chatcmpl-") and j["model"] == "nemochonk-nano", "chat envelope")
    c = j["choices"][0]
    CHECK(c["index"] == 0 and c["message"]["role"] == "assistant" and c["finish_reason"] in ("stop", "length"), "choice shape")
    u = j["usage"]
    CHECK(u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"] and 1 <= u["completion_tokens"] <= 12,
          f"usage {u}")
    CHECK("cached_tokens" in u["prompt_tokens_details"] and "reasoning_tokens" in u["completion_tokens_details"], "usage details")
    CHECK(all(k in j["x_nemo"] for k in ("ttft_ms", "prefill_tok_s", "decode_tok_s")), "x_nemo timings")
    ign = h.get("x-nemo-ignored", "")
    CHECK("top_k" in ign and "user" in ign and "frequency_penalty" in ign, f"x-nemo-ignored: {ign!r}")
    # the model name is echoed back unchanged
    code, _, j2 = jreq(S.port, "POST", "/v1/chat/completions", chat_body(model="claude-sonnet-4-5"))
    CHECK(code == 200 and j2["model"] == "claude-sonnet-4-5", "model echoed as requested")
    # greedy: the same request twice is the same text (the second is a path-B regenerate)
    CHECK(j2["choices"][0]["message"]["content"] == c["message"]["content"], "temp 0 deterministic across requests")
    CHECK(j2["usage"]["prompt_tokens_details"]["cached_tokens"] == j2["usage"]["prompt_tokens"], "regenerate served from the cache")
    CHECK(j2["x_nemo"]["prefix_path"] == "b", f"regenerate = rollback path b ({j2['x_nemo'].get('prefix_path')})")


def t_stream(S):
    code, _, ref = jreq(S.port, "POST", "/v1/chat/completions", chat_body(max_tokens=10))
    code, h, body = req(S.port, "POST", "/v1/chat/completions",
                        chat_body(max_tokens=10, stream=True, stream_options={"include_usage": True}))
    CHECK(code == 200 and h.get("content-type", "").startswith("text/event-stream"), f"stream 200 SSE ({code})")
    CHECK(h.get("transfer-encoding") == "chunked", "chunked SSE response")
    fr = sse_frames(body)
    CHECK(fr and fr[-1] == "[DONE]", "stream ends with data: [DONE]")
    js = [json.loads(f) for f in fr[:-1]]
    CHECK(js[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}, "first chunk: role")
    CHECK(all(x["object"] == "chat.completion.chunk" and x["id"] == js[0]["id"] for x in js), "chunk envelope + one id")
    usage = [x for x in js if "usage" in x]
    CHECK(len(usage) == 1 and usage[0]["choices"] == [] and js[-1] is usage[0], "one usage chunk, last, choices []")
    fin = [x for x in js if x.get("choices") and x["choices"][0]["finish_reason"]]
    CHECK(len(fin) == 1 and fin[0]["choices"][0]["delta"] == {}, "one finish chunk with an empty delta")
    text = "".join(x["choices"][0]["delta"].get("content", "") for x in js if x.get("choices"))
    reasoning = "".join(x["choices"][0]["delta"].get("reasoning_content", "") for x in js if x.get("choices"))
    CHECK(text == ref["choices"][0]["message"]["content"], "streamed content == non-streamed content (greedy)")
    CHECK(reasoning == ref["choices"][0]["message"].get("reasoning_content", ""), "streamed reasoning == non-streamed")
    CHECK(usage and usage[0]["usage"]["completion_tokens"] == ref["usage"]["completion_tokens"], "stream usage == non-stream usage")
    # without include_usage: no usage chunk
    code, _, body = req(S.port, "POST", "/v1/chat/completions", chat_body(max_tokens=4, stream=True))
    js = [json.loads(f) for f in sse_frames(body)[:-1]]
    CHECK(not any("usage" in x for x in js), "no usage chunk without stream_options.include_usage")


def chat_ids_from_cli(text, max_tokens):
    log = out("parity_chat.jsonl")
    p = subprocess.run([ARGS.nemo, "chat", "--weights-dir", ARGS.model, "--backend", "cpu", *SMALL, "--temp", "0",
                        "--dense-skip", "router,idx_k",   # the serve default (P4/longctx): keep the two paths comparable
                        "--max-tokens", str(max_tokens), "--arena-warm", "off", "--log-file", log],
                       input=text + "\n", capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=300, env=env_base())
    CHECK(p.returncode == 0, f"nemo chat exit 0 ({p.returncode}): {p.stderr[-300:]}")
    evs = [json.loads(l) for l in open(log, encoding="utf-8") if l.strip()]
    pre = [e for e in evs if e["ev"] == "phase" and e.get("name") == "prefill"]
    turn = [e for e in evs if e["ev"] == "phase" and e.get("name") == "turn"]
    ids = [pre[0]["first_token"]] + [i for e in evs if e["ev"] == "token" for i in e["ids"]]
    eos = 2   # synthetic tekken: </s> = 2
    if eos in ids:
        ids = ids[:ids.index(eos)]
    return ids[:max_tokens], turn[0]["prompt_tokens"]


def t_parity(S):
    """temp-0 transcript: nemo serve == nemo chat (same prompt ids, same sampled ids)."""
    for text, n in (("hello world", 12), ("Tell me a story about a fox", 20)):
        cli_ids, cli_prompt = chat_ids_from_cli(text, n)
        code, _, j = jreq(S.port, "POST", "/v1/chat/completions",
                          chat_body(text, max_tokens=n, return_token_ids=True, reasoning_effort="high"))
        if not CHECK(code == 200, f"parity request {code}"):
            continue
        sids = j["choices"][0]["token_ids"]
        CHECK(len(j["prompt_token_ids"]) == cli_prompt, f"prompt length serve {len(j['prompt_token_ids'])} == chat {cli_prompt}")
        hs = hashlib.sha256(json.dumps(sids).encode()).hexdigest()[:16]
        hc = hashlib.sha256(json.dumps(cli_ids).encode()).hexdigest()[:16]
        CHECK(hs == hc, f"temp-0 transcript hash serve {hs} == chat {hc} ({sids} vs {cli_ids})")
        print(f"    parity {text!r}: {len(sids)} tokens, sha256 {hs}")


def t_errors(S):
    big = "word " * 400
    code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body(big))
    CHECK(code == 400 and j["error"]["code"] == "context_length_exceeded" and j["error"]["param"] == "messages",
          f"context overflow -> 400 context_length_exceeded ({code} {j})")
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body(tools=tools))
    CHECK(code == 200, f"tools accepted (P2; was 400 tools_not_supported in P1) ({code} {j})")
    code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body(tools=[]))
    CHECK(code == 200, "empty tools list accepted")
    code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body(functions=[{"name": "f"}]))
    CHECK(code == 400 and j["error"]["code"] == "tools_not_supported", f"legacy functions -> 400 ({code} {j})")
    code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body(n=2))
    CHECK(code == 400 and j["error"]["code"] == "n_not_supported", f"n>1 -> 400 ({code})")
    code, _, j = jreq(S.port, "POST", "/v1/chat/completions", raw=b"{not json")
    CHECK(code == 400 and j["error"]["code"] == "invalid_json", f"bad JSON -> 400 ({code})")
    code, _, j = jreq(S.port, "POST", "/v1/chat/completions", raw=b"[1,2]")
    CHECK(code == 400, "non-object body -> 400")
    code, _, j = jreq(S.port, "POST", "/v1/chat/completions",
                      {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}]})
    CHECK(code == 400 and j["error"]["code"] == "unsupported_content", "image part -> 400 unsupported_content")
    code, _, j = jreq(S.port, "POST", "/v1/chat/completions", {"messages": [{"role": "assistant", "content": "x"}, {"role": "user", "content": "y"}, {"role": "assistant", "content": "z"}, {"role": "assistant", "content": "w"}]})
    CHECK(code in (200, 400), f"odd role sequences are answered, not crashed ({code})")
    code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body(max_tokens=100000))
    CHECK(code == 200 and j["usage"]["completion_tokens"] <= 256 - j["usage"]["prompt_tokens"] - 9,
          "max_tokens clamped to ctx - prompt - 9")
    # 413: the live network.max_body_mb
    code, _, rep = admin(S.port, "PUT", "/admin/config", {"network": {"max_body_mb": 1}})
    CHECK(code == 200 and "network.max_body_mb" in rep["applied"], f"max_body_mb applied live ({code} {rep})")
    code, h, b = req(S.port, "POST", "/v1/chat/completions", raw=b"x" * (1024 * 1024 + 10))
    CHECK(code == 413, f"oversized body -> 413 ({code})")
    admin(S.port, "PUT", "/admin/config", {"network": {"max_body_mb": 64}})


def t_stop(S):
    code, _, j = jreq(S.port, "POST", "/v1/completions", {"prompt": "the quick brown fox", "temperature": 0, "max_tokens": 30})
    if not CHECK(code == 200 and j["object"] == "text_completion", f"/v1/completions ({code} {j})"):
        return
    T = j["choices"][0]["text"]
    stop = None
    for i in range(1, len(T) - 2):
        s = T[i:i + 2]
        if s.isascii() and s.strip() and "\ufffd" not in s:
            stop = s
            break
    if stop is None:
        print("    (stop-string check skipped: no ASCII pair in the synthetic text)")
        return
    code, _, j2 = jreq(S.port, "POST", "/v1/completions",
                       {"prompt": "the quick brown fox", "temperature": 0, "max_tokens": 30, "stop": [stop, "\u0000never"]})
    CHECK(code == 200 and j2["choices"][0]["finish_reason"] == "stop", f"stop string -> finish stop ({j2})")
    CHECK(j2["choices"][0]["text"] == T[:T.index(stop)], f"text cut before the stop string ({j2['choices'][0]['text']!r} vs {T!r} / {stop!r})")
    # streamed the same
    code, _, body = req(S.port, "POST", "/v1/completions",
                        {"prompt": "the quick brown fox", "temperature": 0, "max_tokens": 30, "stop": stop, "stream": True})
    fr = sse_frames(body)
    txt = "".join(json.loads(f)["choices"][0]["text"] for f in fr[:-1] if json.loads(f).get("choices"))
    CHECK(fr[-1] == "[DONE]" and txt == T[:T.index(stop)], "streamed stop: same text, never the stop itself")
    # completions with token ids + return_token_ids
    code, _, j3 = jreq(S.port, "POST", "/v1/completions", {"prompt": [1, 1100, 1200, 1300], "temperature": 0, "max_tokens": 4,
                                                           "return_token_ids": True})
    CHECK(code == 200 and j3["prompt_token_ids"] == [1, 1100, 1200, 1300] and len(j3["choices"][0]["token_ids"]) <= 4,
          "completions with prompt ids")
    code, _, j4 = jreq(S.port, "POST", "/v1/completions", {"prompt": [999999]})
    CHECK(code == 400, "prompt id out of range -> 400")


def t_reuse(S):
    """reasoning.history = splice: a client that sends the reply back (without reasoning)
    continues from the cache (path a), turn after turn."""
    msgs = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "first question"}]
    prev = None
    for turn in range(3):
        code, _, j = jreq(S.port, "POST", "/v1/chat/completions",
                          {"messages": msgs, "temperature": 0, "max_tokens": 8, "return_token_ids": True})
        if not CHECK(code == 200, f"turn {turn} ok"):
            return
        u = j["usage"]
        if prev is not None:
            CHECK(j["x_nemo"]["prefix_path"] == "a", f"turn {turn}: path a (got {j['x_nemo']['prefix_path']})")
            CHECK(u["prompt_tokens_details"]["cached_tokens"] >= prev["prompt"] + prev["gen"] - 1,
                  f"turn {turn}: cached {u['prompt_tokens_details']['cached_tokens']} >= previous prompt + reply")
            CHECK(j["prompt_token_ids"][:prev["prompt"] + prev["gen"]] == prev["ids"],
                  f"turn {turn}: prompt = previous prompt + the sampled ids, token-exact")
        content = j["choices"][0]["message"]["content"]
        prev = {"prompt": u["prompt_tokens"], "gen": len(j["choices"][0]["token_ids"]),
                "ids": j["prompt_token_ids"] + j["choices"][0]["token_ids"]}
        if not content:
            print("    (reuse chain stopped: empty synthetic reply)")
            break
        msgs = msgs + [{"role": "assistant", "content": content}, {"role": "user", "content": f"question {turn + 2}"}]
    # verbatim: the same continuation is a rollback (path b) or a reset, never path a
    code, rep, _ = admin(S.port, "PUT", "/admin/config", {"reasoning": {"history": "verbatim"}})
    msgs = [{"role": "user", "content": "verbatim q"}]
    code, _, j = jreq(S.port, "POST", "/v1/chat/completions", {"messages": msgs, "temperature": 0, "max_tokens": 6})
    content = j["choices"][0]["message"]["content"]
    if content:
        msgs += [{"role": "assistant", "content": content}, {"role": "user", "content": "next"}]
        code, _, j2 = jreq(S.port, "POST", "/v1/chat/completions", {"messages": msgs, "temperature": 0, "max_tokens": 6})
        code, _, lg = admin(S.port, "GET", "/admin/logs?tail=20")
        ev = [l for l in lg["lines"] if l["ev"] == "request"][-1]
        CHECK(code == 200 and not ev["spliced"] and not ev["substituted"], f"verbatim: the plain encoding ({ev})")
    admin(S.port, "PUT", "/admin/config", {"reasoning": {"history": "splice"}})


def t_messages(S):
    """POST /v1/messages (Anthropic, design §5.2): shapes, streaming events, count_tokens, errors."""
    code, h, j = jreq(S.port, "POST", "/v1/messages?beta=true", msg_body(), headers=ANTH)
    if not CHECK(code == 200, f"/v1/messages?beta=true 200 ({code} {j})"):
        return
    CHECK(set(j) == {"id", "type", "role", "model", "content", "stop_reason", "stop_sequence", "usage"},
          f"exactly the §5.2 keys, no x_nemo ({sorted(j)})")
    CHECK(j["type"] == "message" and j["role"] == "assistant" and j["model"] == "claude-sonnet-4-5"
          and j["id"].startswith("msg_") and len(j["id"]) == 28, f"message envelope ({j['id']}, {j['model']})")
    CHECK(j["stop_reason"] in ("end_turn", "max_tokens") and j["stop_sequence"] is None, f"stop_reason {j['stop_reason']}")
    u = j["usage"]
    CHECK(set(u) == {"input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens"}
          and u["cache_creation_input_tokens"] == 0 and 1 <= u["output_tokens"] <= 12, f"usage {u}")
    CHECK(all(b["type"] == "text" and b["text"].strip() for b in j["content"]), "thinking not requested: non-empty text blocks only")
    text = "".join(b["text"] for b in j["content"])
    P = u["input_tokens"] + u["cache_read_input_tokens"]
    # count_tokens: the same prompt, no max_tokens needed
    cbody = {"messages": [{"role": "user", "content": "hello world"}], "model": "claude-sonnet-4-5"}
    code, _, ct = jreq(S.port, "POST", "/v1/messages/count_tokens?beta=true", cbody, headers=ANTH)
    CHECK(code == 200 and ct == {"input_tokens": P}, f"count_tokens {ct} == the request's prompt {P}")
    # streaming: event order, nesting, the same text / usage as non-streaming (greedy)
    code, h, body = req(S.port, "POST", "/v1/messages", msg_body(stream=True), headers=ANTH)
    CHECK(code == 200 and h.get("content-type", "").startswith("text/event-stream") and h.get("transfer-encoding") == "chunked",
          f"stream 200 SSE ({code})")
    evs = sse_events(body)
    names = [e for e, _ in evs]
    CHECK(names[:2] == ["message_start", "ping"] and names[-2:] == ["message_delta", "message_stop"], f"event order {names}")
    CHECK(all(d is not None and d["type"] == e for e, d in evs), "every frame: event: <type> + data.type == type")
    ms = evs[0][1]["message"]
    CHECK(ms["content"] == [] and ms["stop_reason"] is None and ms["usage"]["output_tokens"] == 0
          and ms["usage"]["input_tokens"] == P and ms["id"].startswith("msg_"), f"message_start {ms}")
    blocks, nested = stream_blocks(evs)
    CHECK(nested, "content blocks: start / delta / stop nested, indices consecutive")
    CHECK("".join(b.get("text", "") for b in blocks) == text, "streamed text == non-streamed text (greedy)")
    md = evs[-2][1]
    CHECK(md["delta"]["stop_reason"] == j["stop_reason"] and md["delta"]["stop_sequence"] is None
          and md["usage"]["output_tokens"] == u["output_tokens"]
          and md["usage"]["input_tokens"] + md["usage"]["cache_read_input_tokens"] == P, f"message_delta {md}")
    # thinking enabled: blocks in the same order streamed and not; signatures nemo:1:<msg id>
    tb = msg_body("think about foxes", max_tokens=16, thinking={"type": "enabled", "budget_tokens": 2048})
    code, _, jt = jreq(S.port, "POST", "/v1/messages", tb)
    code2, _, bt = req(S.port, "POST", "/v1/messages", dict(tb, stream=True))
    if CHECK(code == 200 and code2 == 200, f"thinking requests ({code} {code2})"):
        sevs = sse_events(bt)
        sblocks, nested = stream_blocks(sevs)
        CHECK(nested and [b["type"] for b in sblocks] == [b["type"] for b in jt["content"]],
              f"thinking: block types streamed {[b['type'] for b in sblocks]} == non-streamed {[b['type'] for b in jt['content']]}")
        CHECK(all(b["signature"] == "nemo:1:" + jt["id"] for b in jt["content"] if b["type"] == "thinking"), "thinking signature nemo:1:<id>")
        sid = sevs[0][1]["message"]["id"]
        CHECK(all(b["signature"] == "nemo:1:" + sid for b in sblocks if b["type"] == "thinking"), "streamed signature_delta nemo:1:<id>")
        CHECK([b.get("thinking", b.get("text")) for b in sblocks] == [b.get("thinking", b.get("text")) for b in jt["content"]],
              "thinking: streamed block texts == non-streamed")
        print(f"    thinking request: blocks {[b['type'] for b in jt['content']]}")
    # a Claude Code shaped request: system blocks + cache_control, server tools, metadata, adaptive thinking, effort
    cc = {"model": "claude-opus-4-1-20250805", "max_tokens": 12, "stream": True, "temperature": 1,
          "system": [{"type": "text", "text": "CC", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "env"}],
          "messages": [{"role": "user", "content": [{"type": "text", "text": "<r>x</r>"},
                                                    {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]},
                       {"role": "system", "content": "mid"},
                       {"role": "user", "content": "go"}],
          "tools": [{"name": "Read", "input_schema": {"type": "object", "properties": {"p": {"type": "string"}},
                                                      "additionalProperties": False}},
                    {"type": "web_search_20250305", "name": "web_search", "max_uses": 5}],
          "tool_choice": {"type": "auto"}, "metadata": {"user_id": "user_x"}, "thinking": {"type": "adaptive"},
          "output_config": {"effort": "medium"}, "context_management": {"edits": [{"type": "clear_thinking_20251015"}]}}
    code, h, body = req(S.port, "POST", "/v1/messages?beta=true", cc, headers=ANTH)
    CHECK(code == 200 and sse_events(body)[-1][0] == "message_stop", f"Claude Code shaped request streams ({code} {body[:300]!r})")
    ign = h.get("x-nemo-ignored", "")
    CHECK(all(k in ign for k in ("metadata", "cache_control", "tools:web_search_20250305", "context_management")),
          f"x-nemo-ignored lists the dropped fields ({ign!r})")
    code, _, c1 = jreq(S.port, "POST", "/v1/messages/count_tokens", {k: cc[k] for k in ("system", "messages", "tools", "model")})
    code, _, c0 = jreq(S.port, "POST", "/v1/messages/count_tokens", {k: cc[k] for k in ("system", "messages", "model")})
    CHECK(c1["input_tokens"] > c0["input_tokens"] > 0, f"count_tokens counts the tools ({c1} > {c0})")
    # count_tokens == the OpenAI prompt of the same conversation (same template, same effort)
    code, _, ct = jreq(S.port, "POST", "/v1/messages/count_tokens",
                       {"system": "S", "tools": [READ_A], "messages": [{"role": "user", "content": "read a.txt"}]})
    code2, _, jo = jreq(S.port, "POST", "/v1/chat/completions",
                        {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "read a.txt"}],
                         "tools": [READ], "reasoning_effort": "low", "max_tokens": 1, "return_token_ids": True})
    CHECK(code == 200 and code2 == 200 and ct["input_tokens"] == len(jo["prompt_token_ids"]),
          f"count_tokens {ct} == OpenAI prompt length {len(jo.get('prompt_token_ids', []))}")
    # errors: the Anthropic shape, request_id == x-request-id
    code, h, j = jreq(S.port, "POST", "/v1/messages", {"messages": [{"role": "user", "content": "x"}]})
    CHECK(anth_error(j, h, "invalid_request_error", 400, code) and j["error"]["message"] == "max_tokens: Field required",
          f"missing max_tokens -> 400 ({code} {j})")
    for bad, what in (({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}, "image"),
                      ({"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "d"}}, "document")):
        code, h, j = jreq(S.port, "POST", "/v1/messages", msg_body(messages=[{"role": "user", "content": [bad]}]))
        CHECK(anth_error(j, h, "invalid_request_error", 400, code), f"{what} block -> 400 ({code} {j})")
    code, h, j = jreq(S.port, "POST", "/v1/messages", raw=b"{nope")
    CHECK(anth_error(j, h, "invalid_request_error", 400, code), f"bad JSON -> 400 Anthropic shape ({code} {j})")
    code, h, j = jreq(S.port, "GET", "/v1/messages")
    CHECK(anth_error(j, h, "invalid_request_error", 405, code), f"GET /v1/messages -> 405 Anthropic shape ({code} {j})")
    code, h, j = jreq(S.port, "POST", "/v1/messages/batches", msg_body())
    CHECK(anth_error(j, h, "not_found_error", 404, code), f"/v1/messages/batches -> 404 not_found_error ({code} {j})")
    # context overflow: the wording Claude Code compacts on, N == count_tokens
    big = "word " * 400
    code, _, cbig = jreq(S.port, "POST", "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": big}]})
    code, h, j = jreq(S.port, "POST", "/v1/messages", msg_body(big))
    CHECK(anth_error(j, h, "invalid_request_error", 400, code)
          and j["error"]["message"] == f"prompt is too long: {cbig['input_tokens']} tokens > 246 maximum",
          f"overflow -> 400 'prompt is too long: N tokens > M maximum' ({j})")
    # stop_sequences: a stop taken from the greedy text
    code, _, j = jreq(S.port, "POST", "/v1/messages", msg_body("the quick brown fox", max_tokens=30))
    T = "".join(b["text"] for b in j["content"])
    stop = next((T[i:i + 2] for i in range(1, len(T) - 2) if T[i:i + 2].isascii() and T[i:i + 2].strip()), None)
    if stop:
        code, _, j2 = jreq(S.port, "POST", "/v1/messages", msg_body("the quick brown fox", max_tokens=30, stop_sequences=[stop]))
        T2 = "".join(b["text"] for b in j2["content"])
        CHECK(j2["stop_reason"] == "stop_sequence" and j2["stop_sequence"] == stop and T2.strip() == T[:T.index(stop)].strip(),
              f"stop_sequences -> stop_reason stop_sequence ({j2['stop_reason']} {j2['stop_sequence']!r})")
    else:
        print("    (stop_sequences check skipped: no ASCII pair in the synthetic text)")


def t_tools(S):
    """Tool calling on both APIs: tools in the prompt, tool_choice 400s, tool history, multi-turn path a."""
    code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body(tools=[READ], return_token_ids=True))
    if not CHECK(code == 200, f"OpenAI tools accepted ({code} {j})"):
        return
    ids = j["prompt_token_ids"]
    CHECK(5 in ids and 6 in ids and ids.index(5) < ids.index(6), "[AVAILABLE_TOOLS] ... [/AVAILABLE_TOOLS] in the prompt")
    m = j["choices"][0]["message"]
    CHECK(j["choices"][0]["finish_reason"] in ("stop", "length", "tool_calls"), "finish_reason")
    for c in m.get("tool_calls") or []:
        CHECK(c["id"].startswith("call_") and c["type"] == "function" and isinstance(c["function"]["arguments"], str), f"tool_call {c}")
    code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body(tools=[READ], tool_choice="none", return_token_ids=True))
    CHECK(code == 200 and 5 not in j["prompt_token_ids"], "tool_choice none: no tools in the prompt")
    for tc in ("required", {"type": "function", "function": {"name": "read_file"}}):
        code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body(tools=[READ], tool_choice=tc))
        CHECK(code == 400 and j["error"]["code"] == "tool_choice_not_supported" and j["error"]["param"] == "tool_choice",
              f"OpenAI tool_choice {tc} -> 400 tool_choice_not_supported ({code} {j})")
    code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body(tools=[{"type": "web_search"}]))
    CHECK(code == 400 and j["error"]["code"] == "unsupported_tool_type", f"non-function tool -> 400 ({code} {j})")
    code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body(messages=[{"role": "tool", "tool_call_id": "c", "content": "r"}]))
    CHECK(code == 400 and j["error"]["code"] == "invalid_tool_message", f"orphan tool message -> 400 ({code} {j})")
    for tc in ({"type": "any"}, {"type": "tool", "name": "read_file"}):
        code, h, j = jreq(S.port, "POST", "/v1/messages", msg_body(tools=[READ_A], tool_choice=tc))
        CHECK(anth_error(j, h, "invalid_request_error", 400, code) and "tool_choice" in j["error"]["message"],
              f"Anthropic tool_choice {tc['type']} -> 400 ({code} {j})")
    code, _, j = jreq(S.port, "POST", "/v1/messages", msg_body(tools=[READ_A], tool_choice={"type": "auto"}))
    CHECK(code == 200 and j["stop_reason"] in ("end_turn", "max_tokens", "tool_use"), f"Anthropic tools accepted ({code})")
    for b in j.get("content", []):
        if b["type"] == "tool_use":
            CHECK(b["id"].startswith("toolu_") and isinstance(b["input"], dict), f"tool_use block {b}")

    # multi-turn tool conversations keep reuse path a (OpenAI): tool history + the reply echoed each turn
    msgs = [{"role": "user", "content": "read a.txt"},
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a.txt\"}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "hello from a.txt"}]
    prev, turns = None, 0
    for turn in range(3):
        code, _, j = jreq(S.port, "POST", "/v1/chat/completions",
                          {"messages": msgs, "tools": [READ], "temperature": 0, "max_tokens": 8, "return_token_ids": True})
        if not CHECK(code == 200, f"tool turn {turn} ({code} {j})"):
            return
        pids = j["prompt_token_ids"]
        CHECK(all(t in pids for t in (5, 9, 32, 7)), "tool history in the prompt ([AVAILABLE_TOOLS] [TOOL_CALLS] [ARGS] [TOOL_RESULTS])")
        if prev is not None:
            CHECK(j["x_nemo"]["prefix_path"] == "a", f"tool turn {turn}: path a (got {j['x_nemo']['prefix_path']})")
            CHECK(pids[:len(prev)] == prev, f"tool turn {turn}: prompt = previous prompt + sampled ids")
            turns += 1
        m = j["choices"][0]["message"]
        if not m.get("content") and not m.get("tool_calls"):
            print("    (tool chain stopped: empty synthetic reply)")
            break
        prev = pids + j["choices"][0]["token_ids"]
        echo = {"role": "assistant", "content": m.get("content")}
        if m.get("tool_calls"):
            echo["tool_calls"] = m["tool_calls"]
            msgs = msgs + [echo] + [{"role": "tool", "tool_call_id": c["id"], "content": "result"} for c in m["tool_calls"]]
        else:
            msgs = msgs + [echo, {"role": "user", "content": f"now file {turn}"}]
    CHECK(turns >= 1, f"at least one OpenAI tool turn checked for path a ({turns})")
    # ... and on the Anthropic API (thinking blocks echoed back, tool_use / tool_result history)
    amsgs = [{"role": "user", "content": "read b.txt"},
             {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_01", "name": "read_file", "input": {"path": "b.txt"}}]},
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "hello from b.txt"}]}]
    prevP, turns = None, 0
    for turn in range(3):
        code, h, j = jreq(S.port, "POST", "/v1/messages",
                          {"messages": amsgs, "tools": [READ_A], "max_tokens": 8, "temperature": 0, "thinking": {"type": "adaptive"}})
        if not CHECK(code == 200, f"anthropic tool turn {turn} ({code} {j})"):
            return
        ev = request_event(S, h["x-request-id"])
        u = j["usage"]
        if prevP is not None:
            CHECK(ev and ev["path"] == "a" and ev["api"] == "anthropic.messages", f"anthropic tool turn {turn}: path a ({ev})")
            CHECK(u["cache_read_input_tokens"] >= prevP - 1, f"anthropic tool turn {turn}: cache_read {u['cache_read_input_tokens']} >= {prevP - 1}")
            turns += 1
        if not j["content"]:
            print("    (anthropic tool chain stopped: empty synthetic reply)")
            break
        prevP = u["input_tokens"] + u["cache_read_input_tokens"] + u["output_tokens"]
        amsgs = amsgs + [{"role": "assistant", "content": j["content"]}]
        uses = [b for b in j["content"] if b["type"] == "tool_use"]
        if uses:
            amsgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": b["id"], "content": "ok"} for b in uses]})
        else:
            amsgs.append({"role": "user", "content": f"and file {turn}?"})
    CHECK(turns >= 1, f"at least one Anthropic tool turn checked for path a ({turns})")


def t_auth():
    S = Server("auth", env={"NEMO_API_KEY": "sk-test-1"})
    try:
        code, _, j = jreq(S.port, "GET", "/v1/models")
        CHECK(code == 401 and j["error"]["code"] == "invalid_api_key", f"no key -> 401 ({code})")
        code, _, _ = jreq(S.port, "GET", "/v1/models", headers={"authorization": "Bearer sk-wrong"})
        CHECK(code == 401, "wrong key -> 401")
        code, _, _ = jreq(S.port, "GET", "/v1/models", headers={"authorization": "Bearer sk-test-1"})
        CHECK(code == 200, "Bearer key -> 200")
        code, _, _ = jreq(S.port, "GET", "/v1/models", headers={"x-api-key": "sk-test-1"})
        CHECK(code == 200, "x-api-key -> 200")
        code, _, _ = jreq(S.port, "GET", "/health")
        CHECK(code == 200, "/health needs no key")
        # Anthropic API: x-api-key (the Anthropic SDK default) or Bearer (ANTHROPIC_AUTH_TOKEN)
        code, h, j = jreq(S.port, "POST", "/v1/messages", msg_body(max_tokens=2))
        CHECK(anth_error(j, h, "authentication_error", 401, code), f"/v1/messages without a key -> 401 Anthropic shape ({code} {j})")
        code, _, _ = jreq(S.port, "POST", "/v1/messages", msg_body(max_tokens=2), headers={"x-api-key": "sk-test-1", **ANTH})
        CHECK(code == 200, "/v1/messages with x-api-key -> 200")
        code, _, _ = jreq(S.port, "POST", "/v1/messages", msg_body(max_tokens=2), headers={"authorization": "Bearer sk-test-1"})
        CHECK(code == 200, "/v1/messages with Bearer -> 200")
        code, _, _ = jreq(S.port, "POST", "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "x"}]},
                          headers={"x-api-key": "sk-wrong"})
        CHECK(code == 401, "count_tokens with a wrong key -> 401")
        code, _, st = admin(S.port, "GET", "/admin/status")
        CHECK(code == 200 and "sk-test-1" not in json.dumps(st), "the key never appears in /admin/status")
        code, _, cfg = admin(S.port, "GET", "/admin/config")
        CHECK(code == 200 and "sk-test-1" not in json.dumps(cfg), "the key never appears in /admin/config")
    finally:
        S.stop()
    CHECK("sk-test-1" not in open(S.log, encoding="utf-8").read(), "the key never appears in the log")


def t_guards():
    S = Server("guards", extra=["--cors-origin", "http://localhost:3000"])
    try:
        code, _, j = jreq(S.port, "GET", "/admin/status")
        CHECK(code == 401 and j["error"]["code"] == "invalid_admin_token", f"admin without token -> 401 ({code})")
        code, _, j = jreq(S.port, "GET", "/admin/status", headers={"x-nemo-admin": "nope"})
        CHECK(code == 401, "admin wrong token -> 401")
        code, _, j = jreq(S.port, "GET", "/admin/status", headers={"x-nemo-admin": TOKEN, "host": "evil.example:6366"})
        CHECK(code == 403 and j["error"]["code"] == "forbidden_host", f"admin with a foreign Host -> 403 ({code})")
        code, _, j = jreq(S.port, "GET", "/v1/models", headers={"host": "rebind.example"})
        CHECK(code == 403, "public API with a foreign Host (DNS rebinding) -> 403")
        code, _, j = jreq(S.port, "GET", "/admin/status", headers={"x-nemo-admin": TOKEN, "origin": "http://evil.example"})
        CHECK(code == 403 and j["error"]["code"] == "forbidden_origin", f"admin with a foreign Origin -> 403 ({code})")
        code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body(), headers={"origin": "http://evil.example"})
        CHECK(code == 403, "a web page cannot drive the API (foreign Origin -> 403)")
        code, h, j = jreq(S.port, "GET", "/v1/models", headers={"origin": "http://localhost:3000"})
        CHECK(code == 200 and h.get("access-control-allow-origin") == "http://localhost:3000", "listed origin gets CORS headers")
        code, h, _ = req(S.port, "OPTIONS", "/v1/chat/completions", headers={"origin": "http://localhost:3000",
                                                                            "access-control-request-method": "POST"})
        CHECK(code == 204 and "POST" in h.get("access-control-allow-methods", ""), f"CORS preflight ({code})")
        code, h, _ = jreq(S.port, "GET", "/v1/models")
        CHECK("access-control-allow-origin" not in h, "no CORS headers without an Origin")
        code, _, j = jreq(S.port, "GET", "/admin/status", headers={"x-nemo-admin": TOKEN, "host": "localhost:1"})
        CHECK(code == 200, "Host localhost accepted")
    finally:
        S.stop()
    S = Server("noadmin", admin=False)
    try:
        code, _, j = jreq(S.port, "GET", "/admin/status", headers={"x-nemo-admin": "x"})
        CHECK(code == 403 and j["error"]["code"] == "admin_disabled", f"NEMO_ADMIN_TOKEN unset -> admin disabled ({code})")
    finally:
        S.stop()


def t_admin(S):
    code, _, st = admin(S.port, "GET", "/admin/status")
    CHECK(code == 200, "status 200")
    need = ("state", "reason", "pid", "uptime_s", "build", "listen", "model", "memory", "cache", "idle", "queue", "request",
            "totals", "config_pending")
    CHECK(all(k in st for k in need), f"status fields: {sorted(st)}")
    CHECK(st["state"] == "ready" and st["pid"] == S.p.pid and st["listen"]["port"] == S.port, "status state / pid / port")
    m = st["model"]
    CHECK(m["loaded"] and m["ctx"] == 256 and m["backend"] == "cpu" and m["spec"] == "off" and m["load_ms"] > 0, f"model {m}")
    mem = st["memory"]
    CHECK(mem["footprint"] > 0 and mem["dense"] > 0 and mem["arena_capacity"] > 0 and mem["kv_reserved"] > 0, f"memory {mem}")
    CHECK(st["queue"] == {"depth": 0, "max": 4} and st["request"] is None, "queue / request")
    CHECK(st["totals"]["requests"] >= 1, "totals count requests")
    # config
    code, _, cfg = admin(S.port, "GET", "/admin/config")
    CHECK(code == 200 and cfg["model"]["ctx"] == 256 and cfg["gen"]["max_tokens_default"] == 4096, f"GET config {code}")
    code, _, rep = admin(S.port, "PUT", "/admin/config", {"gen": {"temperature": 0.5}, "model": {"ctx": 4096},
                                                          "network": {"port": 7777}, "tools": {"enabled": True}, "x_unknown": 1})
    CHECK(code == 200 and set(rep) == {"applied", "needs_reload", "needs_restart", "errors"}, f"PUT shape {rep}")
    CHECK("gen.temperature" in rep["applied"] and "model.ctx" in rep["needs_reload"] and "network.port" in rep["needs_restart"]
          and rep["errors"] == [], f"PUT tiers {rep}")
    code, _, st = admin(S.port, "GET", "/admin/status")
    CHECK("model.ctx" in st["config_pending"]["needs_reload"], "pending reload surfaced in status")
    code, _, cfg = admin(S.port, "GET", "/admin/config")
    CHECK(cfg["gen"]["temperature"] == 0.5 and cfg["model"]["ctx"] == 256, "live field applied, reload field waits")
    code, _, rep = admin(S.port, "PUT", "/admin/config", {"gen": {"temperature": 9, "top_p": "x"}, "model": {"slots": 3}})
    CHECK(code == 400 and len(rep["errors"]) >= 3 and all(set(e) == {"key", "message"} for e in rep["errors"]),
          f"PUT validation errors ({code} {rep})")
    code, _, rep = admin(S.port, "PUT", "/admin/config", raw=b"nope")
    CHECK(code == 400 and rep["errors"], "PUT non-JSON -> 400")
    # put it back (reload tier back to the loaded value, so no reload is pending)
    admin(S.port, "PUT", "/admin/config", {"gen": {"temperature": 1.0}, "model": {"ctx": 256}, "network": {"port": 6366}})
    # reset-cache
    jreq(S.port, "POST", "/v1/chat/completions", chat_body())
    code, _, st = admin(S.port, "GET", "/admin/status")
    CHECK(st["cache"]["slot0_tokens"] > 0, "cache holds the last prompt")
    code, _, r = admin(S.port, "POST", "/admin/reset-cache")
    CHECK(code == 200 and r["status"] == "ok", f"reset-cache ({code} {r})")
    code, _, st = admin(S.port, "GET", "/admin/status")
    CHECK(st["cache"]["slot0_tokens"] == 0, "reset-cache empties slot 0")
    code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body())
    CHECK(code == 200 and j["usage"]["prompt_tokens_details"]["cached_tokens"] == 0, "after reset: cold prefill")
    # logs
    code, _, lg = admin(S.port, "GET", "/admin/logs?tail=5")
    CHECK(code == 200 and 1 <= len(lg["lines"]) <= 5 and all("ev" in l for l in lg["lines"]), f"logs tail ({code})")
    code, _, lg = admin(S.port, "GET", "/admin/logs?tail=2000")
    CHECK(any(l["ev"] == "request" for l in lg["lines"]), "request events in the log ring")
    req_ev = [l for l in lg["lines"] if l["ev"] == "request"][-1]
    CHECK(all(k in req_ev for k in ("id", "api", "model", "prompt_tokens", "cached_tokens", "generated", "ttft_ms",
                                    "decode_tok_s", "finish")), f"request event fields {sorted(req_ev)}")
    CHECK(not any(l["ev"] == "token" for l in lg["lines"]), "per-step token events are debug in serve")
    code, _, lg = admin(S.port, "GET", "/admin/logs?tail=x")
    CHECK(code == 400, "bad tail -> 400")
    code, _, r = admin(S.port, "POST", "/admin/cancel")
    CHECK(code == 200 and r["cancelled"] is None, "cancel with nothing active")
    code, _, r = admin(S.port, "GET", "/admin/load")
    CHECK(code == 405, "GET /admin/load -> 405")


class Streamer(threading.Thread):
    """A streaming request read incrementally on a raw socket (headers, frames, comments)."""

    def __init__(self, port, body, path="/v1/chat/completions"):
        super().__init__(daemon=True)
        self.port, self.body, self.path = port, body, path
        self.buf = b""
        self.done = threading.Event()
        self.started = threading.Event()
        self.sock = None

    def run(self):
        data = json.dumps(self.body).encode()
        s = socket.create_connection(("127.0.0.1", self.port), timeout=120)
        self.sock = s
        s.sendall(f"POST {self.path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                  f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
        try:
            while True:
                c = s.recv(65536)
                if not c:
                    break
                self.buf += c
                self.started.set()
                if b"0\r\n\r\n" in self.buf[-16:]:
                    break
        except OSError:
            pass
        self.done.set()

    def close(self):
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()


def wait_for(pred, timeout=30, step=0.01):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(step)
    return False


def long_body(n=3500):
    # greedy: this prompt runs to the limit on the synthetic model (no early EOS -> no flakes)
    return {"messages": [{"role": "user", "content": "go on forever"}], "temperature": 0, "max_tokens": n, "stream": True}


def busy(S):
    return admin(S.port, "GET", "/admin/status")[2]["state"] == "busy"


def t_lifecycle():
    """Busy-state behaviour on a larger context (long generations to act on)."""
    # --autoload off: step 3 asserts the P1 503-until-load contract (autoload is covered by t_idle)
    S = Server("life", ctx=8192, extra=["--autoload", "off"], env={"NEMO_SERVE_KEEPALIVE_MS": "200"})
    try:
        # events: subscribe first
        evbuf = {"b": b""}
        es = socket.create_connection(("127.0.0.1", S.port), timeout=60)
        es.sendall(f"GET /admin/events HTTP/1.1\r\nHost: 127.0.0.1\r\nx-nemo-admin: {TOKEN}\r\n\r\n".encode())

        def ev_reader():
            try:
                while True:
                    c = es.recv(65536)
                    if not c:
                        break
                    evbuf["b"] += c
            except OSError:
                pass
        et = threading.Thread(target=ev_reader, daemon=True)
        et.start()
        # 1. a long stream; admin cancel ends it with a terminal error frame
        a = Streamer(S.port, long_body())
        a.start()
        CHECK(wait_for(lambda: busy(S)), "state busy while generating")
        code, _, st = admin(S.port, "GET", "/admin/status")
        r = st["request"]
        CHECK(r and r["phase"] in ("prefill", "generating") and r["prompt_tokens"] > 0, f"status.request {r}")
        CHECK(wait_for(lambda: b"event: request_progress" in evbuf["b"], timeout=5), "request_progress events while generating")
        def live():
            r = admin(S.port, "GET", "/admin/status")[2]["request"]
            return r and r["phase"] == "generating" and r["generated"] > 0 and r["tok_s"] > 0 and r["prefill_pos"] >= r["prompt_tokens"]
        CHECK(wait_for(live, timeout=30), "live progress in status (phase generating, generated, tok_s, prefill_pos)")
        # queue full -> 429 with retry-after (live queue depth 0)
        admin(S.port, "PUT", "/admin/config", {"network": {"queue_depth": 0}})
        code, h, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body())
        CHECK(code == 429 and j["error"]["code"] == "rate_limit_exceeded" and h.get("retry-after") == "5",
              f"queue full -> 429 rate_limit_exceeded ({code} {j})")
        code, h, j = jreq(S.port, "POST", "/v1/messages", msg_body())
        CHECK(anth_error(j, h, "overloaded_error", 529, code) and h.get("x-should-retry") == "true"
              and 0 < int(h.get("retry-after", "0")) <= 60, f"queue full -> 529 overloaded_error on /v1/messages ({code} {j} {h})")
        code, _, ct = jreq(S.port, "POST", "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "x"}]})
        CHECK(code == 200 and ct["input_tokens"] > 0, "count_tokens is not queued (answers while busy / queue full)")
        admin(S.port, "PUT", "/admin/config", {"network": {"queue_depth": 4}})
        # a queued streaming request gets its headers + keep-alive comments immediately
        b = Streamer(S.port, {"messages": [{"role": "user", "content": "queued"}], "temperature": 0, "max_tokens": 3,
                              "stream": True})
        b.start()
        CHECK(wait_for(lambda: b": queued 1" in b.buf, timeout=20), f"queued stream: headers + ': queued 1' keep-alive ({b.buf[:200]!r})")
        CHECK(b.buf.startswith(b"HTTP/1.1 200"), "queued stream: 200 headers before it runs")
        # unload without force while busy -> 202 draining (perf2-reload-drain; was 409): nothing is
        # cancelled, the unload waits for the active and the queued request
        code, _, r = admin(S.port, "POST", "/admin/unload")
        CHECK(code == 202 and r["status"] == "draining" and r["action"] == "unload" and r["draining"]
              and r["waiting"]["ahead"] == 2, f"unload while busy -> 202 draining ({code} {r})")
        code, _, r = admin(S.port, "POST", "/admin/cancel")
        CHECK(code == 200 and r["cancelled"], f"admin cancel names the request ({r})")
        CHECK(a.done.wait(60), "cancelled stream ends")
        tail = sse_frames(a.buf.split(b"\r\n\r\n", 1)[1].replace(b"\r\n", b"\n")) if b"\r\n\r\n" in a.buf else []
        errs = [f for f in tail if f.startswith("{\"error\"")]
        CHECK(errs and json.loads(errs[-1])["error"]["code"] == "cancelled", "cancelled stream: terminal error frame")
        CHECK(b.done.wait(60), "the queued request runs after the cancel")
        CHECK(b"data: [DONE]" in b.buf, "queued request completes")
        # the drained unload runs after it; load again for the steps below
        S.wait_state("unloaded")
        CHECK(status(S)["drain"] is None and status(S)["reason"] == "manual", "drained unload done")
        admin(S.port, "POST", "/admin/load")
        S.wait_state("ready")
        # 2. client disconnect cancels the generation
        c = Streamer(S.port, long_body())
        c.start()
        CHECK(wait_for(lambda: b"content" in c.buf or b"reasoning" in c.buf, timeout=30), "stream producing")
        c.close()
        CHECK(wait_for(lambda: admin(S.port, "GET", "/admin/status")[2]["state"] == "ready", timeout=30),
              "client disconnect: the server goes back to ready")
        code, _, lg = admin(S.port, "GET", "/admin/logs?tail=50")
        fins = [l["finish"] for l in lg["lines"] if l["ev"] == "request"]
        CHECK(fins.count("cancelled") >= 2, f"request events record the cancels ({fins})")
        code, _, st = admin(S.port, "GET", "/admin/status")
        gen_after = st["totals"]["generated_tokens"]
        # 3. force unload cancels; then requests get 503 until load
        d = Streamer(S.port, long_body())
        d.start()
        CHECK(wait_for(lambda: busy(S)), "busy again")
        code, _, r = admin(S.port, "POST", "/admin/unload", {"force": True})
        CHECK(code == 202, f"force unload -> 202 ({code})")
        CHECK(d.done.wait(60), "force unload ends the active stream")
        S.wait_state("unloaded")
        code, _, st = admin(S.port, "GET", "/admin/status")
        CHECK(st["state"] == "unloaded" and st["reason"] == "manual" and not st["model"]["loaded"], f"unloaded status {st['state']}")
        code, h, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body())
        CHECK(code == 503 and j["error"]["code"] == "model_not_loaded" and h.get("retry-after") == "5",
              f"unloaded -> 503 model_not_loaded ({code})")
        code, _, j = jreq(S.port, "GET", "/v1/models")
        CHECK(code == 200, "/v1/models while unloaded")
        code, h, j = jreq(S.port, "POST", "/v1/messages", msg_body())
        CHECK(anth_error(j, h, "api_error", 503, code) and h.get("x-should-retry") == "true" and h.get("retry-after") == "5",
              f"unloaded -> 503 on /v1/messages, Anthropic shape + retry headers ({code} {j})")
        code, _, r = admin(S.port, "POST", "/admin/unload")
        CHECK(code == 200, "unload when unloaded -> 200")
        code, _, r = admin(S.port, "POST", "/admin/load")
        CHECK(code == 202, f"load -> 202 ({code})")
        S.wait_state("ready")
        code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body())
        CHECK(code == 200, "requests served again after reload")
        code, _, r = admin(S.port, "POST", "/admin/load")
        CHECK(code == 200, "load when loaded -> 200")
        CHECK(gen_after > 0, "totals")
        # events seen
        time.sleep(0.3)
        es.shutdown(socket.SHUT_RDWR)   # wakes the blocked recv (close() alone does not on macOS)
        es.close()
        et.join(5)
        evs = evbuf["b"].decode("utf-8", "replace")
        for name in ("state", "request_start", "request_progress", "request_end", "load_phase", "log"):
            CHECK(f"event: {name}\n" in evs, f"/admin/events carried '{name}'")
        CHECK("\"state\":\"unloading\"" in evs and "\"state\":\"loading\"" in evs, "state transitions on the bus")
    finally:
        rc = S.stop()
    CHECK(rc == 0, f"exit 0 after the lifecycle run ({rc})")
    lines = [json.loads(l) for l in S.lines if l.startswith("{")]
    states = [l["state"] for l in lines if l.get("ev") == "state"]
    CHECK(states[:2] == ["loading", "ready"] and "unloaded" in states and states[-1] == "stopping",
          f"lifecycle lines on stdout: {states}")


def t_cancel_prefill():
    """perf-cancel-metrics: cancels DURING PREFILL (admin cancel, client disconnect) under spec off and
    spec auto. NEMO_TEST_PREFILL_DELAY_MS stretches each prefill forward of the synthetic model so the
    cancel lands mid-prefill. The request event must carry prompt / cached / prefilled tokens,
    prefill_ms, path and the cancel reason; the summary and status totals count the cancelled
    prefill; the retry works (spec off: continues from the kept prefix, path a)."""
    text = " ".join(f"item{i} lorem ipsum dolor sit amet" for i in range(20))   # ~420 synthetic tokens
    body = {"messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 4}
    # chunked prefill (16 tokens per step), then block prefill: the cancel lands at the end of a 64-token block
    for spec, block, delay in (("off", "0", "20"), ("auto", "0", "20"), ("off", "64", "60"), ("auto", "64", "60")):
        S = Server(f"cancel_{spec}_{block}", ctx=4096, extra=["--spec", spec, "--prefill-block", block],
                   env={"NEMO_TEST_PREFILL_DELAY_MS": delay})
        cancelled = []
        try:
            kept = 0
            for how in ("admin", "client"):
                a = Streamer(S.port, dict(body, stream=True))
                a.start()

                def in_prefill():
                    r = status(S)["request"]
                    return r and r["phase"] == "prefill" and r["prefill_pos"] >= kept + 48
                CHECK(wait_for(in_prefill, timeout=30), f"[{spec}/{how}] request in prefill")
                if how == "admin":
                    code, _, r = admin(S.port, "POST", "/admin/cancel")
                    CHECK(code == 200 and r["cancelled"], f"[{spec}] admin cancel names the request ({r})")
                    CHECK(a.done.wait(60), f"[{spec}] admin-cancelled stream ends")
                    tail = sse_frames(a.buf.split(b"\r\n\r\n", 1)[1].replace(b"\r\n", b"\n")) if b"\r\n\r\n" in a.buf else []
                    errs = [f for f in tail if f.startswith("{\"error\"")]
                    CHECK(errs and json.loads(errs[-1])["error"]["code"] == "cancelled"
                          and json.loads(errs[-1])["error"]["message"] == "generation cancelled",
                          f"[{spec}] terminal error frame unchanged ({errs[-1:]})")
                else:
                    a.close()
                CHECK(wait_for(lambda: state_of(S) == "ready", timeout=30), f"[{spec}/{how}] back to ready")

                def ev():
                    evs = [l for l in admin(S.port, "GET", "/admin/logs?tail=300")[2]["lines"]
                           if l.get("ev") == "request" and l.get("finish") == "cancelled"]
                    return evs[len(cancelled)] if len(evs) > len(cancelled) else None
                CHECK(wait_for(lambda: ev() is not None, timeout=10), f"[{spec}/{how}] cancelled request event")
                e = ev() or {}
                cancelled.append(e)
                CHECK(e.get("cancel_reason") == how and e.get("cancel_phase") == "prefill", f"[{spec}/{how}] reason/phase ({e})")
                CHECK(e.get("prompt_tokens", 0) > 200 and e.get("prefill_ms", 0) > 0 and e.get("prefill_tok_s", 0) > 0,
                      f"[{spec}/{how}] prompt_tokens / prefill_ms set ({e})")
                CHECK(0 < e.get("prefilled_tokens", 0) < e["prompt_tokens"] - e.get("cached_tokens", 0),
                      f"[{spec}/{how}] partial prefilled_tokens ({e})")
                want_path = "c" if kept == 0 else "a"
                CHECK(e.get("path") == want_path, f"[{spec}/{how}] path {want_path} ({e.get('path')})")
                CHECK(e.get("cached_tokens") == kept, f"[{spec}/{how}] cached_tokens ({e})")
                CHECK(e.get("generated") == 0 and e.get("ttft_ms") == 0 and e.get("error") == "generation cancelled",
                      f"[{spec}/{how}] no token, API error text unchanged ({e})")
                pf = [l for l in events(S, "prefix") if l.get("action") == "cancelled_prefill" and l.get("id") == e.get("id")]
                CHECK(pf and pf[-1].get("reason") == how and pf[-1].get("spec") == spec
                      and pf[-1].get("tokens") == e.get("prefilled_tokens") and pf[-1].get("us", 0) > 0
                      and pf[-1].get("prompt_tokens") == e.get("prompt_tokens") and "common" in pf[-1],
                      f"[{spec}/{how}] cancelled_prefill prefix event ({pf[-1:]})")
                # the partial prefix is kept under spec off AND auto (was: reset under auto)
                CHECK(pf and pf[-1].get("cached") == e.get("cached_tokens", 0) + e.get("prefilled_tokens", 0),
                      f"[{spec}/{how}] partial KV kept ({pf[-1:]})")
                if spec == "auto":
                    CHECK(pf and pf[-1].get("mtp_rows") == pf[-1].get("cached"), f"[auto/{how}] MTP rows aligned ({pf[-1:]})")
                kept += e.get("prefilled_tokens", 0)
            st = status(S)
            CHECK(st["totals"].get("cancelled") == 2 and st["totals"].get("cancelled_prefill_ms", 0) > 0
                  and st["totals"]["errors"] == 0, f"[{spec}] status totals ({st['totals']})")
            if spec == "off":
                CHECK(st["cache"]["slot0_tokens"] == kept, f"[off] status cache holds the kept prefix ({st['cache']})")
            # the retry works; spec off continues from the kept prefix
            code, _, j = jreq(S.port, "POST", "/v1/chat/completions", body)
            CHECK(code == 200 and j["choices"][0]["finish_reason"] in ("length", "stop"), f"[{spec}] retry after the cancels ({code})")
            xn = j.get("x_nemo", {})
            cached = j["usage"].get("prompt_tokens_details", {}).get("cached_tokens")
            CHECK(xn.get("prefix_path") == "a" and cached == kept,
                  f"[{spec}] retry reuses the kept prefix ({xn}, cached {cached}, kept {kept})")
            code, _, j2 = jreq(S.port, "POST", "/v1/chat/completions", body)
            CHECK(code == 200 and j2["choices"][0]["message"] == j["choices"][0]["message"],
                  f"[{spec}] greedy output stable after cancel + resume")
            fresh = Server(f"cancel_{spec}_fresh", ctx=4096, extra=["--spec", spec])
            try:
                code, _, j3 = jreq(fresh.port, "POST", "/v1/chat/completions", body)
                CHECK(code == 200 and j3["choices"][0]["message"] == j["choices"][0]["message"],
                      f"[{spec}] resumed output == a fresh server's output")
            finally:
                fresh.stop()
        finally:
            rc = S.stop()
        CHECK(rc == 0, f"[{spec}] exit 0 ({rc})")
        sm = S.summary() or {}
        tot = sum(e.get("prefilled_tokens", 0) for e in cancelled)
        CHECK(sm.get("cancelled_prefills") == 2 and sm.get("cancelled_prefilled_tokens") == tot
              and sm.get("cancelled_prefill_ms", 0) > 0, f"[{spec}] summary counts the cancelled prefills ({sm.get('cancelled_prefills')}, "
              f"{sm.get('cancelled_prefilled_tokens')} vs {tot}, {sm.get('cancelled_prefill_ms')})")
        CHECK("prefilled_tokens" in sm and "prefill_ms" in sm, f"[{spec}] summary keeps prefilled_tokens / prefill_ms")


def t_http_raw(S):
    p = S.port
    # keep-alive: two requests on one connection
    two = (b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
           b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
    r = raw_http(p, two)
    CHECK(r.count(b"HTTP/1.1 200 OK") == 2 and b"Connection: keep-alive" in r and b"Connection: close" in r,
          "pipelined keep-alive requests on one connection")
    # chunked request body
    body = json.dumps(chat_body(max_tokens=3)).encode()
    chunked = b"".join(b"%x\r\n" % len(body[i:i + 17]) + body[i:i + 17] + b"\r\n" for i in range(0, len(body), 17)) + b"0\r\n\r\n"
    r = raw_http(p, b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
                    b"Transfer-Encoding: chunked\r\n\r\n" + chunked)
    CHECK(r.startswith(b"HTTP/1.1 200") and b"chat.completion" in r, f"chunked request body ({r[:60]!r})")
    # Expect: 100-continue
    s = socket.create_connection(("127.0.0.1", p), timeout=20)
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nExpect: 100-continue\r\n"
              b"Content-Length: %d\r\n\r\n" % len(body))
    first = s.recv(1024)
    CHECK(first == b"HTTP/1.1 100 Continue\r\n\r\n", f"100 Continue before the body ({first!r})")
    s.sendall(body)
    rest = b""
    while True:
        c = s.recv(65536)
        if not c:
            break
        rest += c
    s.close()
    CHECK(rest.startswith(b"HTTP/1.1 200"), "then the response")
    # malformed request line -> 400 and close
    r = raw_http(p, b"NONSENSE\r\n\r\n")
    CHECK(r.startswith(b"HTTP/1.1 400") and b"Connection: close" in r, f"malformed -> 400 ({r[:40]!r})")
    r = raw_http(p, b"GET / HTTP/1.1\r\nX: " + b"a" * (70 * 1024) + b"\r\n\r\n")
    CHECK(r.startswith(b"HTTP/1.1 431"), f"oversized headers -> 431 ({r[:40]!r})")
    r = raw_http(p, b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 3\r\nTransfer-Encoding: chunked\r\n\r\n")
    CHECK(r.startswith(b"HTTP/1.1 400"), "Content-Length + Transfer-Encoding -> 400")
    r = raw_http(p, b"GET /health HTTP/1.0\r\n\r\n")
    CHECK(r.startswith(b"HTTP/1.1 200") and b"Connection: close" in r, "HTTP/1.0 -> close")
    r = raw_http(p, b"HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
    CHECK(r.startswith(b"HTTP/1.1 200") and r.endswith(b"\r\n\r\n") and b"Content-Length:" in r, "HEAD: headers only")


def t_lazy_and_cli():
    S = Server("lazy", extra=["--load-on-start", "lazy", "--autoload", "off"], wait_ready=False)
    try:
        S.wait_state("unloaded")
        code, _, st = admin(S.port, "GET", "/admin/status")
        CHECK(st["reason"] == "startup" and not st["model"]["loaded"], f"lazy: unloaded at startup ({st['reason']})")
        code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body())
        CHECK(code == 503, "lazy: 503 before load")
        code, _, ct = jreq(S.port, "POST", "/v1/messages/count_tokens",
                           {"model": "claude-sonnet-4-5", "tools": [READ_A], "messages": [{"role": "user", "content": "hello"}]})
        CHECK(code == 200 and ct["input_tokens"] > 0, f"count_tokens while unloaded ({code} {ct})")
        time.sleep(0.2)
        code, _, st = admin(S.port, "GET", "/admin/status")
        CHECK(st["state"] == "unloaded" and not st["model"]["loaded"], f"count_tokens never triggers a load ({st['state']})")
        code, _, _ = admin(S.port, "POST", "/admin/load")
        S.wait_state("ready")
        code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body())
        CHECK(code == 200, "lazy: served after load")
        # POST /admin/shutdown -> exit 0
        code, _, r = admin(S.port, "POST", "/admin/shutdown")
        CHECK(code == 202, "shutdown -> 202")
        rc = S.p.wait(timeout=60)
        CHECK(rc == 0, f"admin shutdown exits 0 ({rc})")
    finally:
        S.stop()
    s = S.summary()
    CHECK(s and s["status"] == "ok" and s["cmd"] == "serve" and s["exit_code"] == 0, f"summary last ({s})")
    evs = S.log_events()
    CHECK(any(e["ev"] == "shutdown" and e.get("trigger") == "admin" for e in evs), "shutdown event (admin)")
    # usage errors / help
    p = subprocess.run([ARGS.nemo, "serve", "--port", "99999"], capture_output=True, text=True, env=env_base(), timeout=60)
    last = json.loads(p.stdout.strip().splitlines()[-1])
    CHECK(p.returncode == 2 and last["status"] == "usage_error" and last["exit_code"] == 2, f"bad --port -> exit 2 ({p.returncode})")
    p = subprocess.run([ARGS.nemo, "serve", "--help"], capture_output=True, text=True, env=env_base(), timeout=60)
    CHECK(p.returncode == 0 and "--reasoning-history" in p.stdout and "--port" in p.stdout and "/v1/messages" in p.stdout
          and "count_tokens" in p.stdout and "tool_choice" in p.stdout, "serve --help (incl. the Anthropic API + tools)")
    p = subprocess.run([ARGS.nemo, "serve", "--weights-dir", ARGS.model, "--host", "0.0.0.0"], capture_output=True, text=True,
                       env=env_base(), timeout=60)
    CHECK(p.returncode == 2 and "API key" in p.stderr, f"LAN bind without an API key -> exit 2 ({p.returncode})")
    p = subprocess.run([ARGS.nemo, "serve", "--weights-dir", ARGS.scratch + "/nope", "--backend", "cpu", "--port", "0"],
                       capture_output=True, text=True, env=env_base(), timeout=60)
    CHECK(p.returncode == 1 and json.loads(p.stdout.strip().splitlines()[-1])["status"] == "error",
          f"missing weights dir -> exit 1 ({p.returncode})")


def t_port_in_use():
    ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    ls.bind(("127.0.0.1", 0))
    ls.listen(1)
    port = ls.getsockname()[1]
    try:
        p = subprocess.run([ARGS.nemo, "serve", "--weights-dir", ARGS.model, "--backend", "cpu", *SMALL, "--port", str(port),
                            "--arena-warm", "off"], capture_output=True, text=True, env=env_base(), timeout=60)
    finally:
        ls.close()
    last = json.loads(p.stdout.strip().splitlines()[-1])
    CHECK(p.returncode == 3 and last["exit_code"] == 3 and last["status"] == "error", f"port in use -> exit 3 ({p.returncode} {last})")
    CHECK("in use" in p.stderr or "in use" in last.get("error", ""), "port-in-use message")


def t_sigterm():
    warm = out("warm.bin")
    if os.path.exists(warm):
        os.remove(warm)
    S = Server("sigterm", extra=["--arena-warm", "on", "--arena-warm-file", warm, "--arena-warm-interval", "0.05"])
    try:
        code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body())
        CHECK(code == 200, "a request before SIGTERM")
        time.sleep(0.1)
        code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body("again"))
        CHECK(wait_for(lambda: any(e["ev"] == "arena_warm_save" and e["trigger"] == "interval" for e in S.log_events()), 10),
              "interval snapshot save between requests (--arena-warm-interval)")
        # SIGTERM during a long stream: terminal frame, exit 0, snapshot saved
        a = Streamer(S.port, {"messages": [{"role": "user", "content": "x"}], "temperature": 1.0, "max_tokens": 200, "stream": True})
        a.start()
        a.started.wait(30)
    finally:
        rc = S.stop(signal.SIGTERM)
    CHECK(rc == 0, f"SIGTERM -> exit 0 ({rc})")
    s = S.summary()
    CHECK(s and s["status"] == "ok" and s["exit_code"] == 0 and s["cmd"] == "serve", f"summary is the last stdout line ({s})")
    CHECK(json.loads(S.lines[0]).get("ev") == "listening", "first stdout line: listening")
    CHECK(os.path.exists(warm) and os.path.getsize(warm) > 0, "SIGTERM saved the arena snapshot")
    evs = S.log_events()
    saves = [e for e in evs if e["ev"] == "arena_warm_save"]
    CHECK(saves and saves[-1]["ok"] and saves[-1]["trigger"] == "exit", f"arena_warm_save trigger exit ({saves})")
    CHECK(any(e["ev"] == "shutdown" and e.get("trigger") == "signal" for e in evs), "shutdown event (signal)")


# =====================================================================================
# P4 (design §3, §10.3-10.5): auto-idle + reload-on-request, server.lock, the dev real-run
# lock, model.advanced.* through PUT + reload, KV slots
# =====================================================================================
IDLE_MIN = "0.02"     # 1.2 s (--idle-min takes fractions >= 0.016 for tests)
IDLE_S = 1.2


def status(S):
    return admin(S.port, "GET", "/admin/status")[2]


def state_of(S):
    code, _, b = req(S.port, "GET", "/health")
    return json.loads(b)["state"] if code == 200 else None


def events(S, ev):
    return [e for e in S.log_events() if e.get("ev") == ev]


def read_owner(d):
    try:
        with open(os.path.join(d, "owner"), encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return None


def make_lockdir(d, owner):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "owner"), "w", encoding="utf-8") as f:
        f.write(owner + "\n")


def rm_lockdir(d):
    try:
        os.remove(os.path.join(d, "owner"))
    except OSError:
        pass
    try:
        os.rmdir(d)
    except OSError:
        pass


def t_idle():
    """Idle timer -> unload -> a request reloads it (streams get keep-alives while it loads)."""
    # every load takes >= 1 s (NEMO_TEST_LOAD_DELAY_MS) so a request waiting for its autoload is observable
    S = Server("idle", ctx=8192, extra=["--idle-min", IDLE_MIN],
               env={"NEMO_SERVE_KEEPALIVE_MS": "200", "NEMO_TEST_LOAD_DELAY_MS": "1000"})
    dl = S.env["NEMO_DEV_LOCK_DIR"]
    try:
        st = status(S)
        idle = st["idle"]
        CHECK(idle["timer"] == "active" and idle["autoload"] is True and idle["load_on_start"] == "eager"
              and idle["minutes"] == 1 and abs(idle["seconds"] - IDLE_S) < 1e-9, f"status.idle {idle}")
        CHECK(isinstance(idle["unload_at"], int) and time.time() - 1 <= idle["unload_at"] <= time.time() + IDLE_S + 2,
              f"idle.unload_at: unix seconds while loaded + idle ({idle['unload_at']} vs now {time.time():.0f})")
        dv = st["dev_lock"]
        CHECK(dv["held"] and dv["respect"] and dv["path"] == dl and f"pid={S.p.pid} nemo serve (port {S.port})" in (dv["owner"] or ""),
              f"status.dev_lock while loaded {dv}")
        CHECK(read_owner(dl) == dv["owner"], "the dev lockdir's owner file is ours")
        # /admin/*, /health, /v1/models and count_tokens neither reset the timer nor load
        u0 = idle["unload_at"]
        for _ in range(3):
            req(S.port, "GET", "/health")
            req(S.port, "GET", "/v1/models")
            admin(S.port, "GET", "/admin/config")
            jreq(S.port, "POST", "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "x"}]})
            time.sleep(0.1)
        u1 = status(S)["idle"]["unload_at"]
        CHECK(u1 is not None and 0 <= u1 - u0 <= 1, f"non-generation traffic does not move unload_at ({u0} -> {u1})")
        # expiry
        CHECK(wait_for(lambda: state_of(S) == "unloaded", timeout=15), "idle expiry -> unloaded")
        st = status(S)
        CHECK(st["reason"] == "idle" and not st["model"]["loaded"] and st["idle"]["unload_at"] is None
              and st["idle"]["timer"] == "active", f"unloaded status (reason idle, unload_at null) {st['reason']} {st['idle']}")
        CHECK(not st["dev_lock"]["held"] and not os.path.exists(dl), "idle unload releases the dev lock")
        iu = events(S, "idle_unload")
        CHECK(len(iu) == 1 and iu[0]["minutes"] == 0.02 and iu[0]["idle_s"] >= IDLE_S * 0.9 and iu[0]["snapshot"] == "off",
              f"diag idle_unload event {iu}")
        # nothing but a generation request loads
        for _ in range(2):
            req(S.port, "GET", "/health")
            req(S.port, "GET", "/v1/models")
            admin(S.port, "GET", "/admin/status")
            code, _, ct = jreq(S.port, "POST", "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "hi"}]})
            CHECK(code == 200 and ct["input_tokens"] > 0, "count_tokens while unloaded")
        time.sleep(0.3)
        CHECK(state_of(S) == "unloaded", "health / models / admin / count_tokens never trigger a load")
        # an OpenAI stream while unloaded: headers + ': loading' keep-alives at once, then the answer
        a = Streamer(S.port, {"messages": [{"role": "user", "content": "hello"}], "temperature": 0, "max_tokens": 6, "stream": True})
        t0 = time.time()
        a.start()
        CHECK(wait_for(lambda: a.buf.startswith(b"HTTP/1.1 200") and b": loading" in a.buf, timeout=5),
              f"autoload stream: 200 headers + ': loading' before the model is up ({a.buf[:160]!r})")
        CHECK(time.time() - t0 < 0.9, "the headers did not wait for the load")
        st = status(S)
        CHECK(st["state"] == "loading" and st["queue"]["depth"] == 1, f"status while the request waits ({st['state']} {st['queue']})")
        CHECK(a.done.wait(60) and b"data: [DONE]" in a.buf, "autoload stream completes")
        body = a.buf.split(b"\r\n\r\n", 1)[1]
        # the role preamble chunk goes out with the headers; the first generated chunk is the 2nd data frame
        first_gen = body.find(b"data: {", body.find(b"data: {") + 1)
        CHECK(body.count(b": loading") >= 3 and body.rfind(b": loading") < first_gen,
              f"keep-alives every ~200 ms while loading ({body.count(b': loading')}), all before the first token {body[:400]!r}")
        CHECK(any(e.get("trigger") == "request" and e.get("waiting") == 1 for e in events(S, "model_load")),
              "model_load event: trigger request, 1 waiting")
        CHECK(status(S)["dev_lock"]["held"] and os.path.exists(dl), "the reload takes the dev lock again")
        # idle again -> a non-streaming Anthropic request waits for the reload and answers
        CHECK(wait_for(lambda: state_of(S) == "unloaded", timeout=15), "second idle unload")
        t0 = time.time()
        code, h, j = jreq(S.port, "POST", "/v1/messages", msg_body("hi", max_tokens=5))
        CHECK(code == 200 and j["type"] == "message" and j["usage"]["output_tokens"] > 0 and time.time() - t0 >= 0.9,
              f"non-streaming /v1/messages waits for the autoload ({code} {time.time() - t0:.2f} s)")
        # idle again -> an Anthropic stream gets message_start + pings while it loads
        CHECK(wait_for(lambda: state_of(S) == "unloaded", timeout=15), "third idle unload")
        m = Streamer(S.port, msg_body("hi", max_tokens=5, stream=True), path="/v1/messages")
        m.start()
        CHECK(m.done.wait(60) and b"event: message_stop" in m.buf, "autoload Anthropic stream completes")
        mb = m.buf.split(b"\r\n\r\n", 1)[1] if b"\r\n\r\n" in m.buf else b""
        CHECK(mb.find(b"event: message_start") < mb.find(b"event: ping") and mb.count(b"event: ping") >= 3
              and mb.rfind(b"event: ping") < mb.find(b"event: content_block_start"),
              f"message_start + pings while loading ({mb.count(b'event: ping')} pings)")
        # never fires while a request is active or queued: a generation longer than the idle period
        CHECK(wait_for(lambda: state_of(S) == "ready", timeout=30), "ready after the reload")
        n_unload = len(events(S, "idle_unload"))
        g = Streamer(S.port, long_body(1500))
        g.start()
        CHECK(wait_for(lambda: busy(S), timeout=30), "busy with a long generation")
        q = Streamer(S.port, {"messages": [{"role": "user", "content": "queued"}], "temperature": 0, "max_tokens": 3, "stream": True})
        q.start()
        CHECK(wait_for(lambda: b": queued 1" in q.buf, timeout=20), "a second request queued behind it")
        t_busy = time.time()
        CHECK(g.done.wait(120) and b"data: [DONE]" in g.buf, "the long generation completes (no unload under it)")
        CHECK(q.done.wait(60) and b"data: [DONE]" in q.buf, "the queued request completes")
        t_end = time.time()
        busy_s = t_end - t_busy
        print(f"    busy {busy_s:.2f} s (idle period {IDLE_S} s)", flush=True)
        CHECK(len(events(S, "idle_unload")) == n_unload, "no idle unload while active / queued")
        CHECK(wait_for(lambda: state_of(S) == "unloaded", timeout=15), "idle unload after the last request")
        CHECK(time.time() - t_end >= IDLE_S * 0.8, f"... a full idle period after it ({time.time() - t_end:.2f} s)")
        # a live PUT of idle.minutes 0 turns the timer off
        code, _, rep = admin(S.port, "PUT", "/admin/config", {"idle": {"minutes": 0}})
        CHECK(code == 200 and "idle.minutes" in rep["applied"], f"idle.minutes is live ({rep})")
        code, _, _ = admin(S.port, "POST", "/admin/load")
        CHECK(code == 202 and wait_for(lambda: state_of(S) == "ready", timeout=30), "admin load")
        st = status(S)
        CHECK(st["idle"]["timer"] == "off" and st["idle"]["unload_at"] is None and st["idle"]["minutes"] == 0, f"timer off {st['idle']}")
        time.sleep(IDLE_S + 0.3)
        CHECK(state_of(S) == "ready", "minutes 0: never unloads")
    finally:
        rc = S.stop()
    CHECK(rc == 0 and not os.path.exists(dl), f"exit 0, dev lock released ({rc})")
    states = [json.loads(l)["state"] for l in S.lines if l.startswith("{\"ev\":\"state\"")]
    CHECK(states.count("unloaded") >= 4 and states.count("loading") >= 5, f"lifecycle lines on stdout {states}")


def t_pressure():
    """perf2-pressure-guard: the engine-side memory-pressure guard (idle.on_memory_pressure, default on).
    NEMO_TEST_MEM_PRESSURE points at a file the test rewrites (the level the server samples instead of
    sysctl kern.memorystatus_vm_pressure_level) and NEMO_TEST_MEM_PRESSURE_MS shortens the sampling
    period to 100 ms (production: 2 s; 3 critical samples in a row unload). Sustained critical unloads
    the idle model (reason pressure, event pressure_unload) and the next request autoloads; warning, a
    transient and the key off never unload; a generation under critical pressure finishes (never
    cancelled) and the unload waits until nothing is active or queued."""
    lvl = out("pressure_level")

    def setlvl(s):
        with open(lvl + ".tmp", "w", encoding="utf-8") as f:
            f.write(s + "\n")
        os.replace(lvl + ".tmp", lvl)   # atomic: the server never reads half a file

    setlvl("normal")
    S = Server("pressure", ctx=8192, extra=["--idle-min", "0"],
               env={"NEMO_TEST_MEM_PRESSURE": lvl, "NEMO_TEST_MEM_PRESSURE_MS": "100", "NEMO_SERVE_KEEPALIVE_MS": "200"})
    dl = S.env["NEMO_DEV_LOCK_DIR"]
    try:
        CHECK(wait_for(lambda: status(S)["idle"]["memory_pressure"]["samples"] >= 2, timeout=10),
              "the watch samples while ready and idle")
        mp = status(S)["idle"]["memory_pressure"]
        CHECK(mp["enabled"] is True and mp["watching"] is True and mp["source"] == "env" and mp["level"] == "normal"
              and isinstance(mp["available_bytes"], int) and mp["available_bytes"] > 0 and isinstance(mp["checked_at"], int)
              and abs(mp["checked_at"] - time.time()) < 10 and mp["unload_after"] == 3 and abs(mp["interval_s"] - 0.1) < 1e-9
              and mp["unloads"] == 0 and mp["last_unload_at"] is None and mp["deferred"] == 0,
              f"status.idle.memory_pressure {mp}")
        code, _, cfg = admin(S.port, "GET", "/admin/config")
        CHECK(code == 200 and cfg["idle"]["on_memory_pressure"] is True, "GET /admin/config: idle.on_memory_pressure (default true)")
        CHECK(any(e.get("on_memory_pressure") is True for e in events(S, "listening")), "listening event: on_memory_pressure")
        # warning, sustained: the model stays
        setlvl("warning")
        time.sleep(0.8)
        st = status(S)
        CHECK(st["state"] == "ready" and st["idle"]["memory_pressure"]["level"] == "warning", f"warning keeps the model ({st['state']})")
        # a transient critical blip (at most 1-2 samples): the model stays
        setlvl("critical")
        time.sleep(0.05)
        setlvl("normal")
        time.sleep(0.6)
        CHECK(state_of(S) == "ready" and not events(S, "pressure_unload"), "a transient critical sample keeps the model")
        # critical while a generation runs and another waits: both finish; the unload waits for idle
        g = Streamer(S.port, long_body(1500))
        g.start()
        CHECK(wait_for(lambda: busy(S), timeout=30), "busy with a long generation")
        setlvl("critical")
        q = Streamer(S.port, {"messages": [{"role": "user", "content": "queued"}], "temperature": 0, "max_tokens": 3, "stream": True})
        q.start()
        CHECK(wait_for(lambda: b": queued 1" in q.buf or q.done.is_set(), timeout=20), "a second request queued behind it")
        time.sleep(0.5)   # 5 sampling periods under critical pressure while busy
        CHECK(state_of(S) == "busy" or g.done.is_set(), "still generating under critical pressure")
        CHECK(g.done.wait(120) and b"data: [DONE]" in g.buf, "the long generation completes under critical pressure")
        CHECK(q.done.wait(60) and b"data: [DONE]" in q.buf, "the queued request completes under critical pressure")
        CHECK(wait_for(lambda: state_of(S) == "unloaded", timeout=15), "sustained critical -> unloaded once idle")
        st = status(S)
        CHECK(st["reason"] == "pressure" and not st["model"]["loaded"] and st["idle"]["unload_at"] is None,
              f"unloaded (reason pressure) {st['reason']}")
        CHECK(not st["dev_lock"]["held"] and not os.path.exists(dl), "the pressure unload releases the dev lock")
        mp = st["idle"]["memory_pressure"]
        CHECK(mp["unloads"] == 1 and isinstance(mp["last_unload_at"], int) and mp["level"] == "critical"
              and mp["watching"] is False and mp["deferred"] >= 1, f"status after the unload {mp}")
        evs = S.log_events()
        pu = [i for i, e in enumerate(evs) if e.get("ev") == "pressure_unload"]
        rq = [i for i, e in enumerate(evs) if e.get("ev") == "request"]
        CHECK(len(pu) == 1 and len(rq) >= 2 and pu[0] > rq[-1], "pressure_unload after the last request event")
        p = evs[pu[0]] if pu else {}
        CHECK(p.get("level") == "critical" and p.get("samples") == 3 and p.get("interval_ms") == 100 and p.get("avail_bytes", 0) > 0
              and p.get("snapshot") == "off" and p.get("prefix") == "off" and p.get("unload_ms", -1) >= 0, f"pressure_unload event {p}")
        CHECK(all(e.get("finish") != "cancelled" for e in evs if e.get("ev") == "request"), "no request was cancelled")
        CHECK(any(e.get("ev") == "memory_pressure" and e.get("action") == "deferred" and e.get("level") == "critical" for e in evs),
              "memory_pressure deferred: a request started under critical pressure")
        CHECK(not events(S, "idle_unload"), "no idle_unload (timer off)")
        # nothing is sampled while unloaded; a request autoloads (pressure gone) and the model stays
        n0 = status(S)["idle"]["memory_pressure"]["samples"]
        time.sleep(0.5)
        CHECK(status(S)["idle"]["memory_pressure"]["samples"] == n0, "no sampling while unloaded")
        setlvl("normal")
        code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body())
        CHECK(code == 200 and j["usage"]["completion_tokens"] > 0, f"the next request autoloads ({code})")
        CHECK(any(e.get("trigger") == "request" for e in events(S, "model_load")), "model_load trigger request")
        time.sleep(0.6)
        st = status(S)
        CHECK(st["state"] == "ready" and st["dev_lock"]["held"], f"reloaded and kept ({st['state']})")
        # the key is live: off -> critical is ignored; on again -> unloads
        code, _, rep = admin(S.port, "PUT", "/admin/config", {"idle": {"on_memory_pressure": False}})
        CHECK(code == 200 and "idle.on_memory_pressure" in rep["applied"], f"idle.on_memory_pressure is live ({rep})")
        setlvl("critical")
        n0 = status(S)["idle"]["memory_pressure"]["samples"]
        time.sleep(0.8)
        st = status(S)
        mp = st["idle"]["memory_pressure"]
        CHECK(st["state"] == "ready" and mp["enabled"] is False and mp["watching"] is False and mp["samples"] == n0,
              f"off: never sampled, never unloads ({st['state']} {mp})")
        code, _, rep = admin(S.port, "PUT", "/admin/config", {"idle": {"on_memory_pressure": True}})
        CHECK(code == 200 and "idle.on_memory_pressure" in rep["applied"], "turned on again")
        CHECK(wait_for(lambda: state_of(S) == "unloaded", timeout=15), "on again under critical pressure -> unloaded")
        CHECK(len(events(S, "pressure_unload")) == 2, "second pressure_unload")
    finally:
        rc = S.stop()
    CHECK(rc == 0 and not os.path.exists(dl), f"exit 0, dev lock released ({rc})")
    states = [json.loads(l)["state"] for l in S.lines if l.startswith("{\"ev\":\"state\"")]
    CHECK(states.count("unloaded") >= 2 and states.count("loading") >= 2, f"lifecycle lines on stdout {states}")


def t_autoload_off():
    S = Server("noauto", extra=["--idle-min", "0.016", "--autoload", "off"])
    try:
        CHECK(status(S)["idle"]["autoload"] is False, "status.idle.autoload false")
        CHECK(wait_for(lambda: state_of(S) == "unloaded", timeout=15), "idle unload (~1 s)")
        code, h, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body())
        CHECK(code == 503 and j["error"]["code"] == "model_not_loaded" and h.get("retry-after") == "5"
              and "autoload" in j["error"]["message"], f"autoload off -> 503 model_not_loaded + retry-after 5 ({code} {j})")
        code, h, j = jreq(S.port, "POST", "/v1/messages", msg_body())
        CHECK(anth_error(j, h, "api_error", 503, code) and h.get("retry-after") == "5", f"... Anthropic shape ({code} {j})")
        code, h, b = req(S.port, "POST", "/v1/chat/completions", chat_body(stream=True))
        CHECK(code == 503 and h.get("content-type", "").startswith("application/json"), f"... a stream gets a plain 503 ({code})")
        time.sleep(0.2)
        CHECK(state_of(S) == "unloaded", "no load was started")
        # idle.autoload is live: turning it on makes the next request load
        code, _, rep = admin(S.port, "PUT", "/admin/config", {"idle": {"autoload": True}})
        CHECK(code == 200 and "idle.autoload" in rep["applied"], f"PUT idle.autoload (live) {rep}")
        code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body())
        CHECK(code == 200 and j["choices"][0]["message"]["content"] is not None, f"then the request autoloads ({code})")
    finally:
        rc = S.stop()
    CHECK(rc == 0, "exit 0")


def t_lazy_autoload():
    S = Server("lazyauto", extra=["--load-on-start", "lazy", "--idle-min", "0"], wait_ready=False)
    dl = S.env["NEMO_DEV_LOCK_DIR"]
    try:
        S.wait_state("unloaded")
        st = status(S)
        CHECK(st["reason"] == "startup" and st["idle"]["load_on_start"] == "lazy" and st["idle"]["timer"] == "off"
              and st["idle"]["unload_at"] is None, f"lazy: unloaded (startup) at once {st['reason']} {st['idle']}")
        CHECK(not st["dev_lock"]["held"] and not os.path.exists(dl), "lazy: no dev lock before the load")
        code, _, ct = jreq(S.port, "POST", "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "hi"}]})
        CHECK(code == 200 and state_of(S) == "unloaded", "count_tokens does not load")
        code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body())
        CHECK(code == 200 and j["usage"]["completion_tokens"] > 0, f"the first request loads + answers ({code})")
        st = status(S)
        CHECK(st["state"] == "ready" and st["model"]["loaded"] and st["dev_lock"]["held"] and st["idle"]["unload_at"] is None,
              "loaded; minutes 0 -> no unload_at")
        ml = events(S, "model_load")
        CHECK(len(ml) == 1 and ml[0]["trigger"] == "request", f"model_load trigger request {ml}")
    finally:
        rc = S.stop()
    CHECK(rc == 0 and not os.path.exists(dl), "exit 0, dev lock released")


def lock_json(path):
    with open(path, encoding="utf-8") as f:
        return json.loads(f.read())


def t_server_lock():
    lp = out("nest/a/b/server.lock")   # parent dirs are created
    if os.path.exists(lp):
        os.remove(lp)
    dl = out("srvlock_dev.lockdir")
    rm_lockdir(dl)
    env = {"NEMO_LOCK_FILE": lp, "NEMO_DEV_LOCK_DIR": dl}
    S = Server("lock1", env=env)
    try:
        st = os.stat(lp)
        CHECK(st.st_mode & 0o777 == 0o600, f"server.lock mode 0600 ({oct(st.st_mode & 0o777)})")
        j = lock_json(lp)
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "VERSION"), encoding="utf-8") as f:
            version = f.read().strip()
        CHECK(list(j)[:6] == ["pid", "host", "port", "started_at", "version", "admin_token"], f"server.lock keys {list(j)}")
        CHECK(j["pid"] == S.p.pid and j["host"] == "127.0.0.1" and j["port"] == S.port and j["admin_token"] == TOKEN
              and j["version"] == version and isinstance(j["started_at"], int) and abs(j["started_at"] - time.time()) < 120,
              f"server.lock contents {j}")
        # a second server on the same lock: exit 4 with the holder named
        p = subprocess.run([ARGS.nemo, "serve", "--weights-dir", ARGS.model, "--backend", "cpu", *SMALL, "--port", "0",
                            "--arena-warm", "off"], capture_output=True, text=True, env=env_base(env), timeout=60)
        last = json.loads(p.stdout.strip().splitlines()[-1])
        CHECK(p.returncode == 4 and last["exit_code"] == 4 and last["status"] == "error",
              f"second instance -> exit 4 ({p.returncode} {last})")
        CHECK(f"another nemo serve is running (pid {S.p.pid}, port {S.port}" in p.stderr, f"stderr names the holder ({p.stderr.strip()})")
        CHECK(lock_json(lp)["pid"] == S.p.pid, "the holder's lock file is untouched")
        # the admin token is "" without NEMO_ADMIN_TOKEN: checked on the next instance below
    finally:
        rc = S.stop()
    CHECK(rc == 0 and not os.path.exists(lp), f"clean exit removes server.lock ({rc})")
    # SIGKILL: server.lock + the dev lockdir stay behind (stale), the next instance takes both over
    S2 = Server("lock2", env=env, admin=False)
    pid2 = S2.p.pid
    CHECK(lock_json(lp)["admin_token"] == "" and read_owner(dl) and f"pid={pid2} " in read_owner(dl),
          "admin_token '' without NEMO_ADMIN_TOKEN; dev lock held")
    S2.p.kill()
    S2.p.wait(30)
    CHECK(os.path.exists(lp) and lock_json(lp)["pid"] == pid2 and os.path.exists(dl), "SIGKILL leaves stale locks")
    S3 = Server("lock3", env=env)
    try:
        CHECK(lock_json(lp)["pid"] == S3.p.pid and lock_json(lp)["port"] == S3.port, "stale server.lock taken over")
        st = status(S3)
        CHECK(st["state"] == "ready" and st["dev_lock"]["held"] and f"pid={S3.p.pid} " in read_owner(dl),
              f"stale dev lockdir (dead pid) taken over {st['dev_lock']}")
    finally:
        rc = S3.stop()
    CHECK(rc == 0 and not os.path.exists(lp) and not os.path.exists(dl), "clean exit removes both")
    # --lock-file beats the env
    lp2 = out("flag.lock")
    S4 = Server("lock4", extra=["--lock-file", lp2], env=env)
    try:
        CHECK(os.path.exists(lp2) and not os.path.exists(lp), "--lock-file overrides NEMO_LOCK_FILE")
    finally:
        S4.stop()
    CHECK(not os.path.exists(lp2), "removed on exit")


def t_dev_lock():
    dl = out("dev_t.lockdir")
    rm_lockdir(dl)
    foreign = time.strftime("%H:%M:%S") + f" pid={os.getpid()} bench_real.sh (test_serve.py)"
    make_lockdir(dl, foreign)
    S = Server("devlock", env={"NEMO_DEV_LOCK_DIR": dl}, wait_ready=False)
    try:
        t0 = time.time()
        S.wait_state("error", timeout=10)
        CHECK(time.time() - t0 < 3, "a held dev lock fails the load fast")
        st = status(S)
        CHECK(st["reason"] == "dev_lock" and st["model"]["error"].startswith(f"dev lock held by '{foreign}'"),
              f"state error, reason dev_lock, model.error names the owner ({st['reason']} {st['model']['error']})")
        CHECK(st["dev_lock"] == {"respect": True, "held": False, "owner": foreign, "path": dl}, f"status.dev_lock {st['dev_lock']}")
        CHECK(read_owner(dl) == foreign, "the foreign lock is untouched")
        code, h, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body())
        CHECK(code == 503 and j["error"]["code"] == "model_not_loaded" and "dev lock held" in j["error"]["message"],
              f"requests: 503 with the reason (autoload backs off) ({code} {j})")
        CHECK(any(e.get("action") == "refused" and e.get("owner") == foreign for e in events(S, "dev_lock")), "dev_lock refused event")
        rm_lockdir(dl)   # the dev run ends
        code, _, _ = admin(S.port, "POST", "/admin/load")
        CHECK(code == 202, "load")
        S.wait_state("ready")
        st = status(S)
        CHECK(st["dev_lock"]["held"] and st["dev_lock"]["owner"] == read_owner(dl)
              and st["dev_lock"]["owner"].endswith(f"pid={S.p.pid} nemo serve (port {S.port})") and st["model"]["error"] is None,
              f"loaded: we hold it, owner line in the realrun_lock.sh format {st['dev_lock']}")
        CHECK(len(st["dev_lock"]["owner"].split(" ")[0]) == 8, "owner line starts with HH:MM:SS")
        admin(S.port, "POST", "/admin/unload")
        S.wait_state("unloaded")
        CHECK(not os.path.exists(dl) and not status(S)["dev_lock"]["held"], "unload releases it")
        admin(S.port, "POST", "/admin/load")
        S.wait_state("ready")
        CHECK(os.path.exists(dl), "load takes it again")
        acts = [e["action"] for e in events(S, "dev_lock")]
        CHECK(acts[:4] == ["refused", "acquired", "released", "acquired"], f"dev_lock events {acts}")
    finally:
        rc = S.stop()
    CHECK(rc == 0 and not os.path.exists(dl), "shutdown releases it")
    # respect_dev_lock off: loads beside a held lock; turning it on applies at the next load (reload tier)
    make_lockdir(dl, foreign)
    S = Server("devlock_off", extra=["--respect-dev-lock", "off"], env={"NEMO_DEV_LOCK_DIR": dl})
    try:
        st = status(S)
        CHECK(st["state"] == "ready" and st["dev_lock"]["respect"] is False and not st["dev_lock"]["held"],
              f"--respect-dev-lock off: loads beside the held lock {st['dev_lock']}")
        code, _, rep = admin(S.port, "PUT", "/admin/config", {"model": {"respect_dev_lock": True}})
        CHECK(code == 200 and rep["needs_reload"] == ["model.respect_dev_lock"], f"respect_dev_lock is reload tier {rep}")
        admin(S.port, "POST", "/admin/unload")
        S.wait_state("unloaded")
        admin(S.port, "POST", "/admin/load")
        S.wait_state("error")
        CHECK(status(S)["reason"] == "dev_lock", "after the reload it is respected")
    finally:
        S.stop()
    CHECK(read_owner(dl) == foreign, "someone else's lock is never removed")
    # an autoload that fails: the waiting requests get 503 (a stream: its error frame), state error
    S = Server("devlock_lazy", extra=["--load-on-start", "lazy"], env={"NEMO_DEV_LOCK_DIR": dl}, wait_ready=False)
    try:
        S.wait_state("unloaded")
        a = Streamer(S.port, {"messages": [{"role": "user", "content": "hi"}], "temperature": 0, "max_tokens": 4, "stream": True})
        a.start()
        CHECK(a.done.wait(30), "the waiting stream ends")
        body = a.buf.split(b"\r\n\r\n", 1)[1] if b"\r\n\r\n" in a.buf else b""
        errs = [json.loads(f) for f in sse_frames(body.replace(b"\r\n", b"\n")) if f.startswith("{\"error\"")]
        CHECK(a.buf.startswith(b"HTTP/1.1 200") and b": loading" in body and errs
              and "model load failed" in errs[-1]["error"]["message"] and "dev lock held" in errs[-1]["error"]["message"],
              f"autoload failure: the stream had headers + ': loading', then an error frame ({errs})")
        CHECK(state_of(S) == "error" and status(S)["reason"] == "dev_lock", "state error (dev_lock)")
        code, h, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body())
        CHECK(code == 503 and "dev lock held" in j["error"]["message"] and "retries the load in" in j["error"]["message"],
              f"within the 5 s backoff: 503 at once, no load storm ({code} {j})")
    finally:
        S.stop()
    S = Server("devlock_lazy2", extra=["--load-on-start", "lazy"], env={"NEMO_DEV_LOCK_DIR": dl}, wait_ready=False)
    try:
        S.wait_state("unloaded")
        code, h, j = jreq(S.port, "POST", "/v1/messages", msg_body())
        CHECK(anth_error(j, h, "api_error", 503, code) and "model load failed" in j["error"]["message"],
              f"autoload failure: a waiting non-streaming request gets 503 ({code} {j})")
    finally:
        S.stop()
    rm_lockdir(dl)


def t_config_advanced():
    w1, w2 = out("adv_w1.bin"), out("adv_w2.bin")
    for p in (w1, w2):
        if os.path.exists(p):
            os.remove(p)
    S = Server("cfgadv", extra=["--arena-warm", "on", "--arena-warm-file", w1, "--arena-warm-interval", "0"])
    try:
        code, _, cfg = admin(S.port, "GET", "/admin/config")
        a0 = cfg["model"]["advanced"]
        CHECK(a0["arena_restore_pct"] == status(S)["model"]["warm"]["restore_pct"] == 50,
              "omitted restore percentage defaults to half")
        CHECK(code == 200 and a0["io_threads"] == 4 and a0["arena_warm_file"] == "" and a0["mtp2_thresh"] == 0.6
              and cfg["model"]["slots"] == 1 and cfg["model"]["respect_dev_lock"] is True,
              f"GET config: advanced + slots + respect_dev_lock ({a0})")
        new = {"io_threads": 2, "prefetch_width": 8, "mtp2_thresh": 0.5, "mtp2_q2_thresh": 0.3, "arena_warm_file": w2,
               "stall_factor": 5, "dense_warm_threads": 0, "lookup_ngram": 4, "arena_restore_pct": 100}
        code, _, rep = admin(S.port, "PUT", "/admin/config", {"model": {"advanced": new, "respect_dev_lock": False}})
        want = sorted(["model.advanced." + k for k in new] + ["model.respect_dev_lock"])
        CHECK(code == 200 and sorted(rep["needs_reload"]) == want and rep["errors"] == [], f"PUT advanced -> reload tier ({rep})")
        st = status(S)
        CHECK(sorted(st["config_pending"]["needs_reload"]) == want, "pending in status")
        code, _, cfg = admin(S.port, "GET", "/admin/config")
        CHECK(cfg["model"]["advanced"]["io_threads"] == 4, "not applied before the reload")
        code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body())   # a request: the arena changed
        CHECK(code == 200, "a request before the reload")
        # reload: the unload saves the snapshot to the OLD file, the next unload to the new one
        admin(S.port, "POST", "/admin/unload")
        S.wait_state("unloaded")
        CHECK(os.path.exists(w1) and not os.path.exists(w2), "unload saves to the startup arena_warm_file")
        admin(S.port, "POST", "/admin/load")
        S.wait_state("ready")
        code, _, cfg = admin(S.port, "GET", "/admin/config")
        a = cfg["model"]["advanced"]
        CHECK(all(a[k] == v for k, v in new.items()) and cfg["model"]["respect_dev_lock"] is False,
              f"after the reload the advanced keys are applied + round-trip ({a})")
        CHECK(json.dumps(a["mtp2_thresh"]) == "0.5" and json.dumps(a["mtp2_q2_thresh"]) == "0.3", "floats in shortest form")
        st = status(S)
        CHECK(st["config_pending"]["needs_reload"] == [] and st["dev_lock"]["respect"] is False and not st["dev_lock"]["held"],
              "nothing pending; dev lock not taken (respect off)")
        code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body())
        CHECK(code == 200, "serves after the reload")
        admin(S.port, "POST", "/admin/unload")
        S.wait_state("unloaded")
        CHECK(os.path.exists(w2), "the reloaded engine uses the new arena_warm_file")
        # "" = back to the startup value (the --arena-warm-file flag)
        code, _, rep = admin(S.port, "PUT", "/admin/config", {"model": {"advanced": {"arena_warm_file": ""}}})
        CHECK(code == 200 and rep["needs_reload"] == ["model.advanced.arena_warm_file"], f"'' path {rep}")
        admin(S.port, "POST", "/admin/load")
        S.wait_state("ready")
        code, _, cfg = admin(S.port, "GET", "/admin/config")
        CHECK(cfg["model"]["advanced"]["arena_warm_file"] == "", "'' round-trips")
        warm = status(S)["model"]["warm"]
        CHECK(warm["ok"] and warm["restore_pct"] == 100 and warm["restored"] > 0
              and warm["bytes"] > 0 and warm["failed"] == 0, f"full restore after reload ({warm})")
        # tekken is restart tier; validation errors name the key
        code, _, rep = admin(S.port, "PUT", "/admin/config", {"model": {"advanced": {"tekken": "/tmp/other.json"}}})
        CHECK(code == 200 and rep["needs_restart"] == ["model.advanced.tekken"], f"tekken -> restart ({rep})")
        code, _, rep = admin(S.port, "PUT", "/admin/config", {"model": {"advanced": {"io_threads": 99, "sw_dense": "x",
                                                                                     "mtp2_thresh": 2}}})
        keys = sorted(e["key"] for e in rep["errors"])
        CHECK(code == 400 and keys == ["model.advanced.io_threads", "model.advanced.mtp2_thresh", "model.advanced.sw_dense"],
              f"validation ({code} {keys})")
        code, _, rep = admin(S.port, "PUT", "/admin/config", {"model": {"slots": 2, "ctx": 524288}})
        CHECK(code == 400 and [e["key"] for e in rep["errors"]] == ["model.slots"] and "262144" in rep["errors"][0]["message"],
              f"slots 2 with ctx > 262144 rejected ({rep})")
        code, _, rep = admin(S.port, "PUT", "/admin/config", {"model": {"slots": 2}})
        CHECK(code == 200 and rep["needs_reload"] == ["model.slots"], f"slots 2 at ctx 256: reload tier ({rep})")
        admin(S.port, "POST", "/admin/unload")
        S.wait_state("unloaded")
        admin(S.port, "POST", "/admin/load")
        S.wait_state("ready")
        st = status(S)
        CHECK(st["model"]["slots"] == 2 and len(st["cache"]["slots"]) == 2, f"slots applied by the reload {st['cache']}")
    finally:
        rc = S.stop()
    CHECK(rc == 0, "exit 0")


def t_slots():
    """--slots 2: a side request does not evict the main conversation's KV."""
    def conv(S, side=True):
        """main turn, [side request], main follow-up -> the follow-up's status, body, request event, text."""
        code, _, j1 = jreq(S.port, "POST", "/v1/chat/completions", chat_body("tell me about foxes", max_tokens=8))
        a1 = j1["choices"][0]["message"]["content"]
        if side:
            code, _, js = jreq(S.port, "POST", "/v1/chat/completions", chat_body("write a title", max_tokens=4))
        msgs = [{"role": "user", "content": "tell me about foxes"}, {"role": "assistant", "content": a1},
                {"role": "user", "content": "and wolves?"}]
        code, h, j2 = jreq(S.port, "POST", "/v1/chat/completions", {"messages": msgs, "temperature": 0, "max_tokens": 6})
        ev = request_event(S, h.get("x-request-id"))
        return code, j2, ev, j2["choices"][0]["message"]["content"]

    S = Server("slots2", ctx=1024, extra=["--slots", "2"])
    try:
        st = status(S)
        CHECK(st["model"]["slots"] == 2 and len(st["cache"]["slots"]) == 2, f"status: 2 slots {st['cache']}")
        code, j2, ev, txt2 = conv(S)
        CHECK(code == 200 and ev and ev.get("path") == "a" and j2["usage"]["prompt_tokens_details"]["cached_tokens"] > 0,
              f"2 slots: the follow-up reuses its slot after a side request (path {ev and ev.get('path')})")
        sl = status(S)["cache"]["slots"]
        CHECK([s["requests"] for s in sl] == [2, 1]
              and all(s["tokens"] > 0 and isinstance(s["last_used_at"], int) and abs(s["last_used_at"] - time.time()) < 120 for s in sl),
              f"status.cache.slots {sl}")
        code, _, cfg = admin(S.port, "GET", "/admin/config")
        CHECK(cfg["model"]["slots"] == 2, "config model.slots")
    finally:
        S.stop()
    S = Server("slots1", ctx=1024)
    try:
        code, j2, ev, txt1 = conv(S, side=False)
        CHECK(code == 200 and ev and ev.get("path") == "a" and txt1 == txt2,
              f"1 slot without the side request: path a and the same greedy answer as 2 slots with it ({ev and ev.get('path')})")
        code, j2, ev, _ = conv(S)
        CHECK(code == 200 and ev and ev.get("path") in ("c", "b") and status(S)["model"]["slots"] == 1,
              f"1 slot: the side request evicted it (path {ev and ev.get('path')})")
    finally:
        S.stop()
    p = subprocess.run([ARGS.nemo, "serve", "--weights-dir", ARGS.model, "--backend", "cpu", "--slots", "2", "--ctx", "300000",
                        "--port", "0"], capture_output=True, text=True, env=env_base(), timeout=60)
    CHECK(p.returncode == 2 and "262144" in p.stderr + p.stdout, f"--slots 2 with ctx > 262144 -> exit 2 ({p.returncode})")


def ring(S, ev):
    """Events of the /admin/logs ring (immediate; the --log-file is flushed at engine boundaries)."""
    return [l for l in admin(S.port, "GET", "/admin/logs?tail=2000")[2]["lines"] if l.get("ev") == ev]


def ring_all(S):
    return admin(S.port, "GET", "/admin/logs?tail=2000")[2]["lines"]


def sse_tail(st):
    return sse_frames(st.buf.split(b"\r\n\r\n", 1)[1].replace(b"\r\n", b"\n")) if b"\r\n\r\n" in st.buf else []


def t_drain():
    """perf2-reload-drain: POST /admin/reload and /admin/unload drain a busy engine (no cancel), the
    force path keeps the immediate cancel, idle = immediate, admissions while draining wait (pending
    reload / unload with autoload) or get 503 (unload, autoload off), shutdown drops the drain.
    NEMO_TEST_PREFILL_DELAY_MS / NEMO_TEST_DECODE_DELAY_MS stretch the synthetic forwards.
    --prefill-block 0: the prompt must take several prefill steps."""
    text = " ".join(f"item{i} lorem ipsum dolor sit amet" for i in range(20))   # ~420 synthetic tokens
    body = {"messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 4}
    env = {"NEMO_TEST_PREFILL_DELAY_MS": "20", "NEMO_TEST_DECODE_DELAY_MS": "5"}

    def in_prefill(S, pos=48):
        def f():
            r = status(S)["request"]
            return r and r["phase"] == "prefill" and r["prefill_pos"] >= pos
        return wait_for(f, timeout=30)

    def generating(S, n=2):
        def f():
            r = status(S)["request"]
            return r and r["phase"] == "generating" and r["generated"] >= n
        return wait_for(f, timeout=30)

    S = Server("drain", ctx=4096, env=env, extra=["--prefill-block", "0", "--idle-min", "10"])
    try:
        evbuf = {"b": b""}
        es = socket.create_connection(("127.0.0.1", S.port), timeout=60)
        es.sendall(f"GET /admin/events HTTP/1.1\r\nHost: 127.0.0.1\r\nx-nemo-admin: {TOKEN}\r\n\r\n".encode())

        def ev_reader():
            try:
                while True:
                    c = es.recv(65536)
                    if not c:
                        break
                    evbuf["b"] += c
            except OSError:
                pass
        et = threading.Thread(target=ev_reader, daemon=True)
        et.start()
        # ---- 1. reload during an active prefill: the request completes, then the reload applies model.ctx
        code, _, rep = admin(S.port, "PUT", "/admin/config", {"model": {"ctx": 2048}})
        CHECK(code == 200 and rep["needs_reload"] == ["model.ctx"], f"reload-tier change pending ({rep})")
        a = Streamer(S.port, dict(body, stream=True))
        a.start()
        CHECK(in_prefill(S), "[reload] request in prefill")
        rid = status(S)["request"]["id"]
        code, _, r = admin(S.port, "POST", "/admin/reload")
        CHECK(code == 202 and r["status"] == "draining" and r["action"] == "reload" and r["draining"] and not r["forced"]
              and r["waiting"]["active"] == rid and r["waiting"]["ahead"] == 1 and r["replaced"] is None,
              f"[reload] busy -> 202 draining ({code} {r})")
        st = status(S)
        CHECK(st["drain"] and st["drain"]["action"] == "reload" and st["drain"]["waiting_for"] == rid
              and st["drain"]["ahead"] == 1 and isinstance(st["drain"]["since"], int), f"[reload] status.drain ({st['drain']})")
        CHECK(st["idle"]["unload_at"] is None and st["state"] == "busy", f"[reload] no idle deadline while draining ({st['idle']})")
        # a request admitted while the reload is pending waits behind it and runs on the reloaded model
        side = {}

        def side_req():
            side["r"] = jreq(S.port, "POST", "/v1/chat/completions", chat_body("side request", max_tokens=3))
        bt = threading.Thread(target=side_req, daemon=True)
        bt.start()
        CHECK(wait_for(lambda: status(S)["queue"]["depth"] == 1, timeout=10), "[reload] side request queued behind the drain")
        CHECK(status(S)["drain"]["queued_behind"] == 1, "[reload] status.drain.queued_behind")
        CHECK(a.done.wait(60), "[reload] the active stream ends")
        frames = sse_tail(a)
        CHECK(frames and frames[-1] == "[DONE]" and not any(f.startswith("{\"error\"") for f in frames),
              "[reload] the active stream completes normally (no error frame)")
        e = request_event(S, rid) or {}
        CHECK(e.get("finish") in ("length", "stop") and "cancel_reason" not in e and e.get("prompt_tokens", 0) > 200
              and e.get("generated", 0) > 0 and e.get("prefill_ms", 0) > 0, f"[reload] full usage, not cancelled ({e})")
        bt.join(60)
        code, _, j = side.get("r", (0, None, None))
        CHECK(code == 200 and j["usage"]["completion_tokens"] > 0, f"[reload] side request served after the reload ({code})")
        S.wait_state("ready")
        st = status(S)
        CHECK(st["model"]["ctx"] == 2048 and st["drain"] is None and st["config_pending"]["needs_reload"] == []
              and st["totals"]["cancelled"] == 0 and st["totals"]["drains"] == 1, f"[reload] reloaded with model.ctx ({st['model']} {st['totals']})")
        CHECK(isinstance(st["idle"]["unload_at"], int), "[reload] idle timer runs again")
        lines = ring_all(S)
        idx = lambda pred: next((i for i, l in enumerate(lines) if pred(l)), -1)  # noqa: E731
        i_pend = idx(lambda l: l["ev"] == "admin_drain" and l.get("phase") == "pending" and l.get("action") == "reload")
        i_req = idx(lambda l: l["ev"] == "request" and l.get("id") == rid)
        i_done = idx(lambda l: l["ev"] == "admin_drain" and l.get("phase") == "complete" and l.get("action") == "reload")
        i_load = idx(lambda l: l["ev"] == "model_load" and i_done >= 0 and lines.index(l) > i_done)
        CHECK(0 <= i_pend < i_req < i_done < i_load, f"[reload] log order pending/request/complete/load ({i_pend} {i_req} {i_done} {i_load})")
        dn = lines[i_done] if i_done >= 0 else {}
        CHECK(dn.get("waited_for") == rid and dn.get("waited_ms", 0) > 0 and dn.get("ran") == 1, f"[reload] drain complete event ({dn})")
        # ---- 2. unload during generation; a request admitted meanwhile (autoload) loads it again
        g = Streamer(S.port, long_body(60))
        g.start()
        CHECK(generating(S), "[unload] request generating")
        gid = status(S)["request"]["id"]
        code, _, r = admin(S.port, "POST", "/admin/unload")
        CHECK(code == 202 and r["status"] == "draining" and r["action"] == "unload" and r["waiting"]["active"] == gid,
              f"[unload] busy -> 202 draining ({code} {r})")
        n_load = len(ring(S, "model_load"))
        bt = threading.Thread(target=side_req, daemon=True)
        side.clear()
        bt.start()
        CHECK(g.done.wait(60) and b"data: [DONE]" in g.buf, "[unload] the generation completes")
        e = request_event(S, gid) or {}
        CHECK(e.get("finish") == "length" and e.get("generated") == 60 and "cancel_reason" not in e, f"[unload] full generation ({e})")
        bt.join(60)
        code, _, j = side.get("r", (0, None, None))
        CHECK(code == 200, f"[unload] request admitted during the drain served after unload + autoload ({code})")
        loads = ring(S, "model_load")
        CHECK(len(loads) == n_load + 1 and loads[-1]["trigger"] == "request", f"[unload] autoload after the drained unload ({loads[-1:]})")
        CHECK(any(l.get("phase") == "complete" and l.get("action") == "unload" for l in ring(S, "admin_drain")), "[unload] drain complete")
        # plain drained unload, then autoload on the next request
        g = Streamer(S.port, long_body(30))
        g.start()
        CHECK(generating(S), "[unload2] generating")
        code, _, r = admin(S.port, "POST", "/admin/unload", {})
        CHECK(code == 202 and r["status"] == "draining", f"[unload2] draining ({code} {r})")
        CHECK(g.done.wait(60) and b"data: [DONE]" in g.buf, "[unload2] completes")
        S.wait_state("unloaded")
        st = status(S)
        CHECK(st["reason"] == "manual" and not st["model"]["loaded"] and st["drain"] is None, f"[unload2] unloaded ({st['reason']})")
        code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body())
        CHECK(code == 200, "[unload2] autoload works on the next request")
        # ---- 3. force: today's immediate cancel (query and body forms)
        a = Streamer(S.port, dict(body, stream=True))
        a.start()
        CHECK(in_prefill(S), "[force] request in prefill")
        fid = status(S)["request"]["id"]
        code, _, r = admin(S.port, "POST", "/admin/reload?force=1")
        CHECK(code == 202 and r["status"] == "reloading" and r["forced"] and r["cancelled"] == fid and not r["draining"],
              f"[force] reload?force=1 -> 202 reloading, cancelled ({code} {r})")
        CHECK(a.done.wait(60), "[force] stream ends")
        errs = [f for f in sse_tail(a) if f.startswith("{\"error\"")]
        CHECK(errs and json.loads(errs[-1])["error"]["code"] == "cancelled"
              and json.loads(errs[-1])["error"]["message"] == "model reloading: generation cancelled", f"[force] terminal error frame ({errs[-1:]})")
        CHECK(wait_for(lambda: (request_event(S, fid) or {}).get("cancel_reason") == "reload", timeout=10), "[force] cancel_reason reload")
        e = request_event(S, fid) or {}
        CHECK(e.get("cancel_phase") == "prefill" and e.get("prefill_ms", 0) > 0 and e.get("prompt_tokens", 0) > 200,
              f"[force] cancel metrics unchanged ({e})")
        S.wait_state("ready")
        a = Streamer(S.port, dict(body, stream=True))
        a.start()
        CHECK(in_prefill(S), "[force] request in prefill (2)")
        code, _, r = admin(S.port, "POST", "/admin/unload")
        CHECK(code == 202 and r["status"] == "draining", "[force] drain pending")
        code, _, r = admin(S.port, "POST", "/admin/unload", {"force": True})
        CHECK(code == 202 and r["status"] == "unloading" and r["forced"], f"[force] force over a pending drain ({code} {r})")
        CHECK(a.done.wait(60), "[force] stream ends (2)")
        S.wait_state("unloaded")
        CHECK(status(S)["drain"] is None and any(l.get("phase") == "forced" for l in ring(S, "admin_drain")), "[force] drain dropped")
        code, _, r = admin(S.port, "POST", "/admin/reload?force=maybe")
        CHECK(code == 400 and r["error"]["code"] == "invalid_parameter", f"[force] bad force -> 400 ({code})")
        # ---- 4. idle: immediate (reload while unloaded = load; reload / unload while ready act at once)
        code, _, r = admin(S.port, "POST", "/admin/reload")
        CHECK(code == 202 and r["status"] == "loading", f"[idle] reload while unloaded -> loading ({code} {r})")
        S.wait_state("ready")
        n_load = len(ring(S, "model_load"))
        code, _, r = admin(S.port, "POST", "/admin/reload")
        CHECK(code == 202 and r["status"] == "reloading" and not r["draining"], f"[idle] reload -> 202 reloading ({code} {r})")
        CHECK(wait_for(lambda: len(ring(S, "model_load")) == n_load + 1 and state_of(S) == "ready", timeout=30), "[idle] reloaded")
        code, _, r = admin(S.port, "GET", "/admin/reload")
        CHECK(code == 405, "GET /admin/reload -> 405")
        # ---- 5. shutdown with a drain pending: exits promptly, the drain is dropped
        a = Streamer(S.port, dict(body, stream=True))
        a.start()
        CHECK(in_prefill(S), "[shutdown] request in prefill")
        code, _, r = admin(S.port, "POST", "/admin/reload")
        CHECK(code == 202 and r["status"] == "draining", "[shutdown] drain pending")
        t0 = time.time()
        code, _, r = admin(S.port, "POST", "/admin/shutdown")
        CHECK(code == 202, "[shutdown] 202")
        CHECK(a.done.wait(30), "[shutdown] stream ends")
        rc = S.p.wait(timeout=30)
        CHECK(rc == 0 and time.time() - t0 < 20, f"[shutdown] exit 0 without waiting for the drain ({rc}, {time.time() - t0:.1f} s)")
        es.close()
        et.join(5)
        evs = evbuf["b"].decode("utf-8", "replace")
        CHECK("event: drain\n" in evs and "\"phase\":\"pending\"" in evs and "\"phase\":\"complete\"" in evs,
              "/admin/events carried drain pending / complete")
    finally:
        rc = S.stop()
    CHECK(rc == 0, f"drain server exit 0 ({rc})")
    dropped = [e for e in S.log_events() if e.get("ev") == "admin_drain" and e.get("phase") == "dropped"]
    CHECK(dropped and dropped[-1].get("reason") == "shutdown", f"admin_drain dropped at shutdown ({dropped})")
    # ---- 6. autoload off: an unload pending answers new requests 503 (the drain is not disturbed)
    S = Server("drain_off", ctx=4096, env=env, extra=["--prefill-block", "0", "--autoload", "off"])
    try:
        a = Streamer(S.port, dict(body, stream=True))
        a.start()
        CHECK(in_prefill(S), "[off] request in prefill")
        code, _, r = admin(S.port, "POST", "/admin/unload")
        CHECK(code == 202 and r["status"] == "draining", "[off] draining")
        code, h, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body())
        CHECK(code == 503 and j["error"]["code"] == "model_not_loaded" and "unload pending" in j["error"]["message"]
              and h.get("retry-after") == "5", f"[off] 503 while the unload drains ({code} {j})")
        code, h, j = jreq(S.port, "POST", "/v1/messages", msg_body())
        CHECK(anth_error(j, h, "api_error", 503, code) and h.get("x-should-retry") == "true", f"[off] 503 on /v1/messages ({code})")
        CHECK(status(S)["drain"]["action"] == "unload", "[off] drain unchanged")
        CHECK(a.done.wait(60) and b"data: [DONE]" in a.buf, "[off] active request completes")
        S.wait_state("unloaded")
        code, _, r = admin(S.port, "POST", "/admin/load")
        CHECK(code == 202, "[off] load")
        S.wait_state("ready")
    finally:
        rc = S.stop()
    CHECK(rc == 0, f"drain_off exit 0 ({rc})")


def t_prefix_ckpt():
    """perf-prefix-ckpt: --prefix-checkpoints 3 vs off over HTTP, through tools/prefix_ckpt_ab.py (the
    parent's real-weight replay): paths c k k k vs c c c c, identical greedy replies, log events.
    perf2-ckpt-auto: the same under --spec auto (checkpoints saved by the auto prefill, path k
    resumes the MTP rows too): c k k k, replies identical to the plain engine's."""
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "prefix_ckpt_ab.py")
    rows = {}
    runs = [("pfx0", 0, []), ("pfx3", 3, []), ("pfxa3", 3, ["--spec", "auto"])]
    for name, n, spec in runs:
        S = Server(name, ctx=1024, extra=["--prefix-checkpoints", str(n)] + spec)
        try:
            cmd = [sys.executable, "-I", script, "--port", str(S.port), "--system-words", "80", "--max-tokens", "4",
                   "--admin-token", TOKEN]
            if n:
                cmd += ["--compare", out("pfx0_ab.jsonl")]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            with open(out(f"{name}_ab.jsonl"), "w", encoding="utf-8") as f:
                f.write(p.stdout)
            rows[name] = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
            CHECK(p.returncode == 0 and len(rows[name]) == 4, f"replay {name}: rc {p.returncode}, {len(rows[name])} steps {p.stderr[-400:]}")
            code, _, cfg = admin(S.port, "GET", "/admin/config")
            CHECK(code == 200 and cfg["model"]["advanced"]["prefix_checkpoints"] == n, f"config prefix_checkpoints {name}")
            if spec:
                CHECK(cfg["model"]["spec"] == "auto", f"config spec auto ({cfg['model'].get('spec')})")
        finally:
            S.stop()
        if n:
            evs = S.log_events()
            rb = [e for e in evs if e["ev"] == "prefix" and e.get("action") == "rollback_checkpoint"]
            pc = [e for e in evs if e["ev"] == "prefix_ckpt"]
            init = [e for e in evs if e["ev"] == "init"]
            warn = [e for e in evs if "prefix checkpoints need" in str(e.get("msg", ""))]
            s = S.summary()
            CHECK(len(rb) == 3 and all(0 < e["to"] <= e["common"] for e in rb), f"{name}: 3 rollback_checkpoint events ({rb})")
            CHECK(len(pc) == 4 and all(e["copies"] + e["refreshed"] >= 1 for e in pc), f"{name}: prefix_ckpt per prefill ({pc})")
            CHECK(init and init[0].get("prefix_checkpoints", {}).get("per_slot") == 3, f"{name}: init prefix_checkpoints")
            CHECK(not warn, f"{name}: no 'disabled' warning ({warn})")
            CHECK(s and s.get("prefix_checkpoints", {}).get("restores") == 3,
                  f"{name}: summary prefix_checkpoints ({s and s.get('prefix_checkpoints')})")
    if all(len(rows.get(k, [])) == 4 for k, _, _ in runs):
        p0 = [r["prefix_path"] for r in rows["pfx0"]]
        CHECK(p0 == ["c", "c", "c", "c"], f"off: every miss resets ({p0})")
        for name in ("pfx3", "pfxa3"):
            pk = [r["prefix_path"] for r in rows[name]]
            CHECK(pk == ["c", "k", "k", "k"] and all(r["cached_tokens"] > 0 for r in rows[name][1:]), f"{name}: path k ({rows[name]})")
            CHECK(all(r.get("same_ids") for r in rows[name]), f"{name}: greedy replies identical to the plain engine")
            CHECK([r["cached_tokens"] for r in rows[name]] == [r["cached_tokens"] for r in rows["pfx3"]],
                  f"{name}: same restore points as plain")
            print(f"    replay {name}: " + ", ".join(f"{r['step']} {r['prefix_path']} cached {r['cached_tokens']}/{r['prompt_tokens']}"
                                              for r in rows[name]))


def t_prefix_spill():
    """perf2-prefix-spill: --slots 1 with --prefix-spill on: a side request no longer costs the main
    conversation its cache (spilled before the reset, restored on its return: path a, same greedy
    reply as without the side request); the bank files are 0600 in a 0700 directory and go with
    /admin/reset-cache and a clean exit. Off (pinned off by the synthetic Server fixture here): no
    files, no events."""
    def conv(S, side=True):
        code, _, j1 = jreq(S.port, "POST", "/v1/chat/completions", chat_body("tell me about foxes", max_tokens=8))
        a1 = j1["choices"][0]["message"]["content"]
        if side:
            jreq(S.port, "POST", "/v1/chat/completions", chat_body("write a title", max_tokens=4))
        msgs = [{"role": "user", "content": "tell me about foxes"}, {"role": "assistant", "content": a1},
                {"role": "user", "content": "and wolves?"}]
        code, h, j2 = jreq(S.port, "POST", "/v1/chat/completions", {"messages": msgs, "temperature": 0, "max_tokens": 6})
        ev = request_event(S, h.get("x-request-id"))
        return code, j2, ev, j2["choices"][0]["message"]["content"]

    d = out("spill")
    base = os.path.join(d, "bank.bin")
    S = Server("spill_ref", ctx=1024)   # the reference: no side request, feature off
    try:
        _, jr, evr, ref = conv(S, side=False)
        ref_cached = jr["usage"]["prompt_tokens_details"]["cached_tokens"]
    finally:
        S.stop()
    CHECK(not [e for e in S.log_events() if e["ev"] == "prefix_spill"], "off: no prefix_spill events")
    S = Server("spill_on", ctx=1024, extra=["--prefix-spill", "on", "--prefix-spill-file", base, "--prefix-spill-min-tokens", "16"])
    try:
        code, _, cfg = admin(S.port, "GET", "/admin/config")
        adv = cfg["model"]["advanced"]
        CHECK(adv["prefix_spill"] is True and adv["prefix_spill_file"] == base and adv["prefix_spill_min_tokens"] == 16,
              f"config prefix_spill keys ({adv.get('prefix_spill')}, {adv.get('prefix_spill_file')}, {adv.get('prefix_spill_min_tokens')})")
        code, j2, ev, txt = conv(S)
        cached = j2["usage"]["prompt_tokens_details"]["cached_tokens"]
        CHECK(code == 200 and ev and ev.get("path") == "a" and cached > 0 and cached == ref_cached and evr and evr.get("path") == "a",
              f"1 slot + spill: the follow-up after a side request is path a again (path {ev and ev.get('path')}, cached {cached} vs {ref_cached})")
        CHECK(txt == ref, f"same greedy reply as without the side request ({txt!r} vs {ref!r})")
        f0 = base + ".0"
        CHECK(os.path.exists(f0) and (os.stat(f0).st_mode & 0o777) == 0o600 and (os.stat(d).st_mode & 0o777) == 0o700,
              "bank entry 0: mode 0600 in a 0700 directory")
        code, _, lg = admin(S.port, "GET", "/admin/logs?tail=300")
        sp = [l for l in lg["lines"] if l.get("ev") == "prefix_spill"]
        acts = [l["action"] for l in sp]
        # the main cache is spilled before the side request's reset; at the follow-up the side cache (above
        # min_tokens here) is spilled in turn, then the main one comes back
        CHECK(acts[:4] == ["load", "save", "save", "restore"] and sp[1]["trigger"] == "reset" and sp[2]["trigger"] == "restore"
              and sp[3]["reuse"] == sp[1]["tokens"] == cached and sp[3]["kept"] is True,
              f"events load, save (reset), save (restore), restore ({[(l['action'], l.get('trigger'), l.get('tokens'), l.get('reuse')) for l in sp]})")
        code, _, j = admin(S.port, "POST", "/admin/reset-cache")
        CHECK(code == 200 and not os.path.exists(f0) and not os.path.exists(base + ".1"), "reset-cache removes the bank files")
        conv(S)
        CHECK(os.path.exists(f0), "spilled again after the reset")
    finally:
        rc = S.stop()
    CHECK(rc == 0 and not os.path.exists(base + ".0") and not os.listdir(d), f"clean exit removes the bank (rc {rc}, {os.listdir(d)})")
    # (serve-only flag validation: test_serve.cpp prefix_spill_core; no other subcommand is run here)
    # tools/prefix_spill_ab.py (the parent's real-weight replay): off with the side requests (every main
    # turn re-prefills), the uninterrupted reference (--no-side), on with the side requests: main2 / main3
    # restored on path a|b with the reference's prompts and greedy replies
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "prefix_spill_ab.py")
    rows = {}
    for name, on, flags in (("off", False, []), ("ref", False, ["--no-side"]),
                            ("on", True, ["--compare", out("spill_ab_ref.jsonl"), "--expect-spill", "--log-tail"])):
        extra = ["--prefix-spill", "on", "--prefix-spill-file", base, "--prefix-spill-min-tokens", "16"] if on else []
        S = Server(f"spill_ab_{name}", ctx=1024, extra=extra)
        try:
            cmd = [sys.executable, "-I", script, "--port", str(S.port), "--system-words", "60", "--max-tokens", "6",
                   "--admin-token", TOKEN, *flags]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            with open(out(f"spill_ab_{name}.jsonl"), "w", encoding="utf-8") as f:
                f.write(p.stdout)
            rows[name] = {r["step"]: r for r in (json.loads(l) for l in p.stdout.splitlines() if l.startswith('{"step"'))}
            CHECK(p.returncode == 0 and len(rows[name]) == (3 if name == "ref" else 5),
                  f"replay {name}: rc {p.returncode}, {len(rows[name])} steps {p.stderr[-400:]}")
        finally:
            S.stop()
    if all(len(rows.get(n, {})) for n in ("off", "ref", "on")):
        off, ref, on = rows["off"], rows["ref"], rows["on"]
        CHECK([off[k]["prefix_path"] for k in ("main1", "main2", "main3")] == ["c", "c", "c"],
              f"off: every main turn after a side request re-prefills ({[r['prefix_path'] for r in off.values()]})")
        CHECK([ref[k]["prefix_path"] for k in ("main1", "main2", "main3")] == ["c", "a", "a"], "reference: path a")
        CHECK(all(on[k]["prefix_path"] == ref[k]["prefix_path"] and on[k]["cached_tokens"] == ref[k]["cached_tokens"]
                  and on[k].get("same_prompt") and on[k].get("same_ids") and on[k].get("spill_reused", k == "main1")
                  for k in ("main1", "main2", "main3")),
              f"on == the uninterrupted reference: paths, cached_tokens, prompts, greedy replies ({list(on.values())})")
        print("    replay (on): " + ", ".join(f"{k} {r['prefix_path']} cached {r['cached_tokens']}/{r['prompt_tokens']}"
                                         for k, r in on.items()))
    CHECK(not os.listdir(d), f"bank removed after the replay servers' exit ({os.listdir(d)})")


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemo", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--tag", default="opt")
    ap.add_argument("--only", default="", help="comma list of test names (default: all)")
    ARGS = ap.parse_args()
    os.makedirs(ARGS.scratch, exist_ok=True)
    t0 = time.time()
    S = Server("main")
    shared = [t_basic, t_chat, t_stream, t_parity, t_errors, t_stop, t_reuse, t_messages, t_tools, t_admin, t_http_raw]
    alone = [t_auth, t_guards, t_lifecycle, t_lazy_and_cli, t_port_in_use, t_sigterm,
             # P4
             t_idle, t_autoload_off, t_lazy_autoload, t_server_lock, t_dev_lock, t_config_advanced, t_slots,
             # perf-cancel-metrics
             t_cancel_prefill,
             # perf-prefix-ckpt
             t_prefix_ckpt,
             # perf2-pressure-guard
             t_pressure,
             # perf2-reload-drain
             t_drain,
             # perf2-prefix-spill
             t_prefix_spill]
    if ARGS.only:
        keep = set(ARGS.only.split(","))
        shared = [t for t in shared if t.__name__ in keep]
        alone = [t for t in alone if t.__name__ in keep]
    failed_tests = 0
    try:
        for t in shared:
            before = G["failed"]
            t1 = time.time()
            try:
                t(S)
            except Exception as e:  # noqa: BLE001
                G["failed"] += 1
                print(f"    EXCEPTION: {type(e).__name__}: {e}", flush=True)
            print(f"{t.__name__:18s} {'ok' if G['failed'] == before else 'FAILED'} ({(time.time() - t1) * 1000:.0f} ms)", flush=True)
            failed_tests += G["failed"] != before
    finally:
        rc = S.stop()
    CHECK(rc == 0, f"main server exit 0 ({rc}; stderr tail {S.err[-3:]})")
    for t in alone:
        before = G["failed"]
        t1 = time.time()
        try:
            t()
        except Exception as e:  # noqa: BLE001
            G["failed"] += 1
            print(f"    EXCEPTION: {type(e).__name__}: {e}", flush=True)
        print(f"{t.__name__:18s} {'ok' if G['failed'] == before else 'FAILED'} ({(time.time() - t1) * 1000:.0f} ms)", flush=True)
        failed_tests += G["failed"] != before
    n = len(shared) + len(alone)
    print(f"test_serve.py ({ARGS.tag}): {n} tests, {G['checks']} checks, {G['failed']} failed, {time.time() - t0:.1f} s")
    return 1 if G["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
