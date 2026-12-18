#!/usr/bin/env python3
"""End-to-end tests for `nemo serve` (docs/design-gui-app.md P1): the OpenAI-compatible API,
the admin API, the HTTP layer and the process lifecycle.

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


def env_base(extra=None):
    e = dict(os.environ)
    e.setdefault("ASAN_OPTIONS", "abort_on_error=1:detect_leaks=0")
    e.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
    e.pop("NEMO_API_KEY", None)
    e.pop("NEMO_ADMIN_TOKEN", None)
    if extra:
        e.update(extra)
    return e


class Server:
    """One `nemo serve` process on an ephemeral port (--port 0; the port comes from the
    {"ev":"listening"} stdout line)."""

    def __init__(self, name, extra=(), env=None, admin=True, ctx=None, wait_ready=True):
        self.log = out(name + ".jsonl")
        args = ["--ctx", str(ctx), "--arena-mb", "1", "--chunk", "16"] if ctx else SMALL
        self.cmd = [ARGS.nemo, "serve", "--weights-dir", ARGS.model, "--backend", "cpu", *args, "--port", "0",
                    "--arena-warm", "off", "--log-file", self.log, *extra]
        e = env_base(env)
        if admin:
            e["NEMO_ADMIN_TOKEN"] = TOKEN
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
    CHECK(code == 400 and j["error"]["code"] == "tools_not_supported", f"tools -> 400 ({code} {j})")
    code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body(tools=[]))
    CHECK(code == 200, "empty tools list accepted")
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
    code, _, rep = admin(S.port, "PUT", "/admin/config", {"gen": {"temperature": 9, "top_p": "x"}, "model": {"slots": 2}})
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
    S = Server("life", ctx=8192, env={"NEMO_SERVE_KEEPALIVE_MS": "200"})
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
        admin(S.port, "PUT", "/admin/config", {"network": {"queue_depth": 4}})
        # a queued streaming request gets its headers + keep-alive comments immediately
        b = Streamer(S.port, {"messages": [{"role": "user", "content": "queued"}], "temperature": 0, "max_tokens": 3,
                              "stream": True})
        b.start()
        CHECK(wait_for(lambda: b": queued 1" in b.buf, timeout=20), f"queued stream: headers + ': queued 1' keep-alive ({b.buf[:200]!r})")
        CHECK(b.buf.startswith(b"HTTP/1.1 200"), "queued stream: 200 headers before it runs")
        # unload without force while busy -> 409
        code, _, r = admin(S.port, "POST", "/admin/unload")
        CHECK(code == 409, f"unload while busy -> 409 ({code} {r})")
        code, _, r = admin(S.port, "POST", "/admin/cancel")
        CHECK(code == 200 and r["cancelled"], f"admin cancel names the request ({r})")
        CHECK(a.done.wait(60), "cancelled stream ends")
        tail = sse_frames(a.buf.split(b"\r\n\r\n", 1)[1].replace(b"\r\n", b"\n")) if b"\r\n\r\n" in a.buf else []
        errs = [f for f in tail if f.startswith("{\"error\"")]
        CHECK(errs and json.loads(errs[-1])["error"]["code"] == "cancelled", "cancelled stream: terminal error frame")
        CHECK(b.done.wait(60), "the queued request runs after the cancel")
        CHECK(b"data: [DONE]" in b.buf, "queued request completes")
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
    S = Server("lazy", extra=["--load-on-start", "lazy"], wait_ready=False)
    try:
        S.wait_state("unloaded")
        code, _, st = admin(S.port, "GET", "/admin/status")
        CHECK(st["reason"] == "startup" and not st["model"]["loaded"], f"lazy: unloaded at startup ({st['reason']})")
        code, _, j = jreq(S.port, "POST", "/v1/chat/completions", chat_body())
        CHECK(code == 503, "lazy: 503 before load")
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
    CHECK(p.returncode == 0 and "--reasoning-history" in p.stdout and "--port" in p.stdout, "serve --help")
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


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemo", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--tag", default="opt")
    ARGS = ap.parse_args()
    os.makedirs(ARGS.scratch, exist_ok=True)
    t0 = time.time()
    S = Server("main")
    shared = [t_basic, t_chat, t_stream, t_parity, t_errors, t_stop, t_reuse, t_admin, t_http_raw]
    alone = [t_auth, t_guards, t_lifecycle, t_lazy_and_cli, t_port_in_use, t_sigterm]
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
