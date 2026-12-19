#!/usr/bin/env python3
"""Black-box HTTP fuzz of `nemo serve` (docs/design-gui-app.md P4, §10.4).

Runs a server on the SYNTHETIC CPU model (build/diag_synth; nothing here opens weights/** or
~/Downloads/**) and throws deterministic random traffic at it from a few worker threads for a
fixed budget: random bytes, mutated valid requests, chunked-encoding abuse, pipelining, partial
requests + early closes, streams dropped mid-flight, random JSON bodies on every API route,
random admin calls (PUT /admin/config docs, load / unload / cancel / reset-cache / events / logs;
never shutdown) with and without the token. The short idle timer (--idle-min 0.05 = 3 s) and
the admin unloads make the autoload path part of the traffic.

Asserts: the process never dies, /health answers throughout, no 500s (except P1's answer to a
request cancelled by a concurrent POST /admin/cancel), a valid request still
gets 200 at the end, SIGTERM exits 0, the request log is consistent (perf-cancel-metrics: every
cancelled request names its cancel_reason / cancel_phase; a cancelled prefill reports its prompt,
path, prefill time and forwarded tokens; completed requests keep prefilled = prompt - cached; the
summary's cancelled_prefills / cancelled_prefilled_tokens equal the sums over the request events;
NEMO_TEST_PREFILL_DELAY_MS=2 lets drops and admin cancels land mid-prefill), and the server's stderr has no AddressSanitizer /
UndefinedBehaviorSanitizer report (run it with build/nemo_san). With --leaks (macOS) the
server is first checked with `leaks` (the binary must carry get-task-allow; tests/run_fuzz.sh
signs a copy) after the traffic: 0 leaks required.

Worker i draws everything from random.Random(seed * 1000 + i), so a seed replays the same
cases (interleaving aside).

usage: fuzz_serve.py --nemo BIN --model DIR --scratch DIR [--seconds 20] [--seed 1] [--workers 4] [--leaks]
"""
import argparse
import json
import os
import random
import re
import signal
import socket
import subprocess
import sys
import threading
import time

TOKEN = "fuzz-admin-token-0123456789"
SAN_RE = re.compile(r"AddressSanitizer|UndefinedBehaviorSanitizer|runtime error:|LeakSanitizer|SUMMARY: ")

KEYS = ["model", "messages", "role", "content", "type", "text", "max_tokens", "max_completion_tokens", "stream",
        "stream_options", "include_usage", "temperature", "top_p", "min_p", "seed", "stop", "stop_sequences", "n",
        "tools", "tool_choice", "function", "name", "parameters", "input_schema", "arguments", "tool_calls", "id",
        "tool_call_id", "tool_use_id", "system", "thinking", "budget_tokens", "reasoning_effort", "response_format",
        "json_schema", "schema", "prompt", "logprobs", "echo", "cache_control", "image_url", "url", "source", "metadata",
        "network", "gen", "reasoning", "idle", "minutes", "autoload", "queue_depth", "advanced", "io_threads", "force",
        "tail", "default", "expose", "history", "policy", "version", "app", "tools", "enabled"]
ROLES = ["user", "assistant", "system", "tool", "developer", "x", ""]
STRS = ["", "hi", "hello world", "[INST]", "[/INST]", "</s>", "<s>", "[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]",
        "\u0000", "\ud7ff\ue000", "\U0001F600" * 3, "a" * 300, "\\", "\"", "{\"x\":1}", "nemochonk-nano", "auto", "none",
        "required", "function", "text", "image", "tool_use", "tool_result", "thinking", "enabled", "adaptive", "high",
        "low", "max", "json_object", "json_schema", "data:image/png;base64,AAAA", "http://x/y.png"]
PATHS = ["/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/models",
         "/v1/models/nemo", "/health", "/admin/status", "/admin/config", "/admin/logs", "/admin/load", "/admin/unload",
         "/admin/cancel", "/admin/reset-cache", "/admin/events", "/", "/v1", "/v1/embeddings", "/admin", "/%00",
         "/v1/chat/completions?x=1", "/admin/logs?tail=-1", "/admin/logs?tail=99999999999", "/admin/logs?tail=%zz"]
METHODS = ["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD", "PATCH", "G\x00T", "post", "CONNECT"]
# reload-tier keys a random PUT could make "valid" and expensive (a 1M ctx, another weights dir)
UNSAFE_MODEL = {"weights_dir", "backend", "ctx", "arena_mb", "slots", "chunk", "dense", "lm_head", "spec", "warm_start"}


def rand_value(r, depth=0):
    k = r.random()
    if depth > 3 or k < 0.25:
        return r.choice(STRS)
    if k < 0.4:
        return r.choice([0, 1, -1, 2, 7, 64, 4096, 2 ** 31, -2 ** 63, 2 ** 64, 10 ** 30])
    if k < 0.5:
        return r.choice([0.0, 0.5, 1.0, 2.5, -0.1, 1e308, 1e-300, float("inf"), float("nan")])
    if k < 0.58:
        return r.choice([True, False, None])
    if k < 0.78:
        return [rand_value(r, depth + 1) for _ in range(r.randrange(0, 4))]
    return {r.choice(KEYS): rand_value(r, depth + 1) for _ in range(r.randrange(0, 5))}


def chat_like(r):
    """A plausible request (often valid) with small generations."""
    msgs = []
    for _ in range(r.randrange(1, 4)):
        m = {"role": r.choice(ROLES[:4]) if r.random() < 0.9 else r.choice(ROLES), "content": r.choice(STRS)}
        if r.random() < 0.15:
            m["content"] = [{"type": r.choice(["text", "image_url", "x"]), "text": r.choice(STRS)}]
        if r.random() < 0.1:
            m["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": r.choice(STRS)}}]
        msgs.append(m)
    if msgs[-1]["role"] not in ("user", "tool") and r.random() < 0.7:
        msgs.append({"role": "user", "content": "go"})
    b = {"messages": msgs, "max_tokens": r.randrange(0, 9), "temperature": r.choice([0, 0.7, 1.0])}
    if r.random() < 0.5:
        b["stream"] = True
    if r.random() < 0.2:
        b["tools"] = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
        b["tool_choice"] = r.choice(["auto", "none", "required", {"type": "function", "function": {"name": "f"}}])
    if r.random() < 0.2:
        b["stop"] = [r.choice(STRS)]
    for _ in range(r.randrange(0, 3)):   # sprinkle random fields
        b[r.choice(KEYS)] = rand_value(r)
    return b


def messages_like(r):
    b = chat_like(r)
    b.pop("tools", None)
    b.pop("tool_choice", None)
    b["model"] = r.choice(["claude-sonnet-4-5", "nemo", ""])
    if r.random() < 0.3:
        b["system"] = r.choice(STRS)
    if r.random() < 0.2:
        b["thinking"] = r.choice([{"type": "enabled", "budget_tokens": 1024}, {"type": "adaptive"}, {"type": "x"}])
    if r.random() < 0.2:
        b["tools"] = [{"name": "f", "input_schema": {"type": "object"}}]
    return b


def json_bytes(r, obj):
    if r.random() < 0.85:
        try:
            return json.dumps(obj, allow_nan=r.random() < 0.3, ensure_ascii=r.random() < 0.5).encode("utf-8", "surrogatepass")
        except ValueError:
            return b"{}"
    s = json.dumps(obj, ensure_ascii=False).encode("utf-8", "surrogatepass")   # then truncate / corrupt
    if s and r.random() < 0.5:
        s = s[:r.randrange(len(s))]
    return mutate(r, s, 3)


def mutate(r, b, n):
    b = bytearray(b)
    for _ in range(n):
        if not b:
            b += bytes([r.randrange(256)])
            continue
        at = r.randrange(len(b))
        op = r.randrange(5)
        if op == 0:
            b[at] = r.randrange(256)
        elif op == 1:
            b[at:at] = bytes([r.choice(b"\r\n:{}[]\",0 \x00\xff")])
        elif op == 2:
            del b[at:at + r.randrange(1, 8)]
        elif op == 3:
            b[at:at] = b[:r.randrange(1, 64)]
        else:
            b[at:at] = str(r.choice([0, -1, 2 ** 33, 99999999999999999999])).encode()
    return bytes(b)


def http_req(r, method, path, body=None, headers=None, close=True, chunked=False):
    h = [f"{method} {path} HTTP/1.1", "Host: 127.0.0.1"]
    if close:
        h.append("Connection: close")
    for k, v in (headers or {}).items():
        h.append(f"{k}: {v}")
    if body is not None:
        if chunked:
            h.append("Transfer-Encoding: chunked")
            parts, i = [], 0
            while i < len(body):
                n = r.randrange(1, 40)
                ext = r.choice(["", ";x=1", ";" + "e" * 50])
                parts.append(b"%x%s\r\n" % (len(body[i:i + n]), ext.encode()) + body[i:i + n] + b"\r\n")
                i += n
            payload = b"".join(parts) + b"0\r\n" + (b"X-Trailer: 1\r\n" if r.random() < 0.3 else b"") + b"\r\n"
        else:
            h.append(f"Content-Type: application/json")
            h.append(f"Content-Length: {len(body)}")
            payload = body
    else:
        payload = b""
    return ("\r\n".join(h) + "\r\n\r\n").encode("latin-1", "replace") + payload


def gen_case(r):
    """(bytes to send, mode) -- mode: read (wait for the answer; 1 s of silence ends it) | quick
    (malformed input: 0.3 s of silence) | drop (close after a little) | slow (send in pieces)."""
    k = r.random()
    auth = {"x-nemo-admin": TOKEN} if r.random() < 0.8 else ({"x-nemo-admin": "wrong"} if r.random() < 0.5 else {})
    if k < 0.08:
        return bytes(r.randrange(256) for _ in range(r.randrange(0, 1500))), "quick"
    if k < 0.36:
        path = r.choice(["/v1/chat/completions", "/v1/completions"])
        b = chat_like(r)
        if path == "/v1/completions":
            b = {"prompt": r.choice(STRS), "max_tokens": r.randrange(0, 9), "stream": r.random() < 0.5}
        data = http_req(r, "POST", path, json_bytes(r, b), chunked=r.random() < 0.2)
        if r.random() < 0.2:
            return mutate(r, data, r.randrange(1, 6)), "quick"
        return data, ("drop" if r.random() < 0.15 else "read")
    if k < 0.56:
        path = "/v1/messages/count_tokens" if r.random() < 0.3 else "/v1/messages"
        hd = {"anthropic-version": "2023-06-01"} if r.random() < 0.7 else {}
        data = http_req(r, "POST", path, json_bytes(r, messages_like(r)), hd, chunked=r.random() < 0.2)
        if r.random() < 0.2:
            return mutate(r, data, r.randrange(1, 6)), "quick"
        return data, ("drop" if r.random() < 0.15 else "read")
    if k < 0.70:   # admin
        p = r.choice(["/admin/status", "/admin/config", "/admin/logs?tail=%d" % r.randrange(-5, 3000), "/admin/load",
                      "/admin/unload", "/admin/cancel", "/admin/reset-cache", "/admin/events"])
        if p == "/admin/config" and r.random() < 0.7:
            doc = rand_value(r) if r.random() < 0.3 else {
                "gen": {"temperature": rand_value(r), "max_tokens_default": r.choice([1, 8, 64, -1, "x"])},
                "idle": {"minutes": r.choice([0, 1, 5, 721, -1, 0.5, "x"]), "autoload": rand_value(r)},
                "network": {"queue_depth": r.choice([0, 1, 4, 16, 17, "x"]), "cors_origins": rand_value(r)},
                "reasoning": {"expose": r.choice(["separate", "inline", "hidden", "x"])},
                "model": {"advanced": {r.choice(["io_threads", "mtp2_thresh", "sw_dense", "stall_factor"]): rand_value(r)},
                          "respect_dev_lock": rand_value(r), "aliases": rand_value(r)},
                r.choice(KEYS): rand_value(r)}
            if isinstance(doc, dict) and isinstance(doc.get("model"), dict):
                for key in UNSAFE_MODEL:
                    doc["model"].pop(key, None)
            return http_req(r, "PUT", p, json_bytes(r, doc), auth), "read"
        if p == "/admin/events":
            return http_req(r, "GET", p, None, auth, close=False), "drop"
        body = json_bytes(r, {"force": r.random() < 0.3}) if p == "/admin/unload" and r.random() < 0.5 else None
        return http_req(r, "POST" if p not in ("/admin/status", "/admin/config") and not p.startswith("/admin/logs") else "GET",
                        p, body, auth), "read"
    if k < 0.80:   # method / path / header abuse
        hd = {}
        for _ in range(r.randrange(0, 4)):
            hd[r.choice(["Content-Length", "Transfer-Encoding", "Expect", "Connection", "X-" + "h" * r.randrange(1, 200),
                         "Authorization", "Origin", "Host"])] = r.choice(["-1", "chunked", "100-continue", "close", "gzip",
                                                                           "Bearer x", "http://evil", "", "9" * 30, "a\x01b"])
        data = http_req(r, r.choice(METHODS), r.choice(PATHS), json_bytes(r, rand_value(r)) if r.random() < 0.5 else None, hd)
        return mutate(r, data, r.randrange(0, 4)), "quick"
    if k < 0.88:   # pipelining
        reqs = [http_req(r, "GET", r.choice(["/health", "/v1/models", "/admin/status"]), None, {"x-nemo-admin": TOKEN},
                         close=False) for _ in range(r.randrange(2, 6))]
        tail = http_req(r, "POST", "/v1/chat/completions", json_bytes(r, chat_like(r)))
        return b"".join(reqs) + mutate(r, tail, r.randrange(0, 3)), "quick"
    if k < 0.94:   # partial request then close / slow send
        data = http_req(r, "POST", "/v1/chat/completions", json_bytes(r, chat_like(r)))
        return data[:r.randrange(1, max(2, len(data)))], r.choice(["drop", "slow"])
    # streams dropped mid-flight
    b = chat_like(r)
    b["stream"] = True
    b["max_tokens"] = r.randrange(4, 64)
    return http_req(r, "POST", "/v1/chat/completions", json_bytes(r, b)), "drop"


class Stats:
    def __init__(self):
        self.mu = threading.Lock()
        self.cases = 0
        self.status = {}
        self.no_reply = 0
        self.admin_cancelled = 0
        self.bad = []

    def add(self, code):
        with self.mu:
            self.cases += 1
            if code is None:
                self.no_reply += 1
            else:
                self.status[code] = self.status.get(code, 0) + 1


def run_case(port, data, mode, r, stats):
    try:
        s = socket.create_connection(("127.0.0.1", port), timeout=5)
    except OSError as e:
        stats.add(None)
        return f"connect: {e}"
    code = None
    buf = b""
    try:
        s.settimeout(5)
        if mode == "slow":
            for i in range(0, len(data), 7):
                s.sendall(data[i:i + 7])
                time.sleep(0.002)
        else:
            s.sendall(data)
        if mode == "drop":
            time.sleep(r.random() * 0.05)
            buf = b""
            try:
                s.settimeout(0.05)
                buf = s.recv(4096)
            except OSError:
                pass
        else:
            # an incomplete request (a mutated Content-Length, a cut body) leaves the server waiting
            # for more: give up after a stretch of silence
            s.settimeout(0.3 if mode == "quick" else 1.0)
            buf = b""
            t0 = time.time()
            while len(buf) < (1 << 20) and time.time() - t0 < 5:
                try:
                    c = s.recv(65536)
                except socket.timeout:
                    break
                if not c:
                    break
                buf += c
        m = re.match(rb"HTTP/1\.1 (\d{3})", buf)
        code = int(m.group(1)) if m else None
    except OSError:
        pass
    finally:
        try:
            s.close()
        except OSError:
            pass
    stats.add(code)
    if code == 500:
        body = buf.split(b"\r\n\r\n", 1)[1][:300] if b"\r\n\r\n" in buf else b""
        # P1: a non-streaming request cancelled by POST /admin/cancel (another worker) answers
        # 500 "generation cancelled" -- expected here; any other 500 is a server bug
        if b'"generation cancelled"' in body:
            with stats.mu:
                stats.admin_cancelled += 1
            return None
        return f"500 ({body!r}) for {data[:400]!r}"
    return None


def health(port, timeout=10):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            s = socket.create_connection(("127.0.0.1", port), timeout=5)
            s.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
            buf = b""
            while True:
                c = s.recv(65536)
                if not c:
                    break
                buf += c
            s.close()
            if buf.startswith(b"HTTP/1.1 200"):
                return json.loads(buf.split(b"\r\n\r\n", 1)[1])
        except (OSError, ValueError):
            pass
        time.sleep(0.05)
    return None


def http_json(port, method, path, body=None, timeout=60):
    import urllib.request
    import urllib.error
    data = json.dumps(body).encode() if body is not None else None
    rq = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method,
                                headers={"content-type": "application/json", "x-nemo-admin": TOKEN})
    try:
        with urllib.request.urlopen(rq, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, None


def check_request_log(log, fails):
    """perf-cancel-metrics invariants over the run's request events + the exit summary. Returns the
    number of requests cancelled during prefill."""
    try:
        with open(log, encoding="utf-8") as f:
            evs = [json.loads(l) for l in f if l.strip()]
    except (OSError, ValueError) as e:
        fails.append(f"request log unreadable: {e}")
        return 0
    reqs = [e for e in evs if e.get("ev") == "request"]
    summ = [e for e in evs if e.get("ev") == "summary"]
    bad = []
    pf = [e for e in reqs if e.get("cancel_phase") == "prefill"]
    for e in reqs:
        fin = e.get("finish")
        if fin == "cancelled":
            if e.get("cancel_reason") not in ("client", "admin", "shutdown", "unload", "overflow") or \
                    e.get("cancel_phase") not in ("queued", "prefill", "decode"):
                bad.append(("cancel fields", e))
            elif e["cancel_phase"] == "prefill" and not (e.get("prompt_tokens", 0) > 0 and e.get("path") in ("a", "b", "c", "s")
                                                         and e.get("prefill_ms", 0) > 0 and e.get("prefilled_tokens", 0) > 0
                                                         and e.get("generated") == 0):
                bad.append(("cancelled prefill", e))
        elif "cancel_reason" in e:
            bad.append(("cancel_reason on a non-cancelled request", e))
        if fin in ("stop", "length", "tool_calls") and e.get("prefilled_tokens") != e.get("prompt_tokens", 0) - e.get("cached_tokens", 0):
            bad.append(("prefilled != prompt - cached", e))
    if bad:
        fails.append(f"{len(bad)} inconsistent request events, e.g. {bad[:2]}")
    if not summ:
        fails.append("no summary line in the log")
    else:
        s = summ[-1]
        want_n, want_t = len(pf), sum(e.get("prefilled_tokens", 0) for e in pf)
        if s.get("cancelled_prefills") != want_n or s.get("cancelled_prefilled_tokens") != want_t:
            fails.append(f"summary cancelled_prefills {s.get('cancelled_prefills')} / tokens {s.get('cancelled_prefilled_tokens')} "
                         f"!= request events {want_n} / {want_t}")
    return len(pf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemo", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--leaks", action="store_true", help="check the live server with macOS `leaks` after the traffic")
    ap.add_argument("--tag", default="san")
    a = ap.parse_args()
    os.makedirs(a.scratch, exist_ok=True)
    env = dict(os.environ)
    env.pop("NEMO_API_KEY", None)
    env["NEMO_ADMIN_TOKEN"] = TOKEN
    env["NEMO_LOCK_FILE"] = os.path.join(a.scratch, f"{a.tag}_server.lock")
    env["NEMO_DEV_LOCK_DIR"] = os.path.join(a.scratch, f"{a.tag}_dev.lockdir")
    env.setdefault("ASAN_OPTIONS", "abort_on_error=1:detect_leaks=0")
    env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
    env["NEMO_TEST_PREFILL_DELAY_MS"] = "2"   # cancels / drops also land mid-prefill (test aid, core.cpp)
    log = os.path.join(a.scratch, f"{a.tag}_fuzz.jsonl")
    cmd = [a.nemo, "serve", "--weights-dir", a.model, "--backend", "cpu", "--ctx", "256", "--arena-mb", "1", "--chunk", "16",
           "--port", "0", "--arena-warm", "off", "--log-file", log, "--idle-min", "0.05", "--queue", "4"]
    err_path = os.path.join(a.scratch, f"{a.tag}_stderr.txt")
    errf = open(err_path, "w+", encoding="utf-8", errors="replace")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf, text=True, env=env)
    port = None
    t0 = time.time()
    while time.time() - t0 < 60 and port is None and p.poll() is None:
        line = p.stdout.readline()
        if line.startswith("{") and "\"listening\"" in line:
            port = json.loads(line)["port"]
    if port is None:
        print(f"fuzz_serve: server did not start (rc {p.poll()})")
        return 1
    threading.Thread(target=lambda: [None for _ in p.stdout], daemon=True).start()   # drain stdout
    fails = []
    if not health(port, 60):
        fails.append("no /health before the fuzz")
    stats = Stats()
    stop_at = time.time() + a.seconds

    def worker(i):
        r = random.Random(a.seed * 1000 + i)
        n = 0
        while time.time() < stop_at and not fails:
            data, mode = gen_case(r)
            e = run_case(port, data, mode, r, stats)
            if e:
                with stats.mu:
                    stats.bad.append(e)
            n += 1
            if n % 40 == 0:
                if p.poll() is not None:
                    fails.append(f"server exited during the fuzz (rc {p.returncode})")
                    return
                if health(port, 15) is None:
                    fails.append("/health stopped answering")
                    return

    ths = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(a.workers)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(a.seconds + 120)
    if p.poll() is not None:
        fails.append(f"server died (rc {p.returncode})")
    else:
        h = health(port, 30)
        if h is None:
            fails.append("/health after the fuzz")
        # restore a sane config (a fuzz PUT may have set queue_depth 0 / autoload off) and check a real answer
        http_json(port, "PUT", "/admin/config", {"network": {"queue_depth": 4}, "idle": {"autoload": True, "minutes": 15},
                                                 "gen": {"max_tokens_default": 4096, "temperature": 1.0}})
        http_json(port, "POST", "/admin/cancel")
        code, j = None, None
        for _ in range(3):
            code, j = http_json(port, "POST", "/v1/chat/completions",
                                {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 4, "temperature": 0})
            if code == 200:
                break
            time.sleep(1)
        if code != 200 or not j or j.get("object") != "chat.completion":
            fails.append(f"a valid request after the fuzz -> {code}")
        if a.leaks and p.poll() is None:
            # quiesce: nothing active / queued, then look for unreachable allocations
            t1 = time.time()
            while time.time() - t1 < 20:
                c, st = http_json(port, "GET", "/admin/status")
                if c == 200 and st and st["queue"]["depth"] == 0 and st["request"] is None:
                    break
                time.sleep(0.1)
            time.sleep(0.5)
            lk = subprocess.run(["leaks", "-quiet", str(p.pid)], capture_output=True, text=True, timeout=300)
            summary = [l for l in lk.stdout.splitlines() if "leaks for" in l]
            print(f"    leaks: rc {lk.returncode}: {summary[-1].strip() if summary else lk.stdout.strip()[-200:]}")
            if "not debuggable" in lk.stdout + lk.stderr:
                fails.append("leaks: process not debuggable (sign the binary with get-task-allow)")
            elif lk.returncode != 0:
                fails.append("leaks found:\n" + lk.stdout[-3000:])
    if p.poll() is None:
        p.send_signal(signal.SIGTERM)
    try:
        rc = p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill()
        rc = p.wait()
        fails.append("SIGTERM: no exit within 60 s")
    if rc != 0:
        fails.append(f"exit code {rc} after SIGTERM")
    errf.seek(0)
    serr = errf.read()
    errf.close()
    san = [l for l in serr.splitlines() if SAN_RE.search(l)]
    if san:
        fails.append("sanitizer report:\n" + "\n".join(san[:40]))
    if stats.bad:
        fails.append(f"{len(stats.bad)} bad responses, e.g. {stats.bad[:3]}")
    n_pf_cancel = check_request_log(log, fails)
    codes = " ".join(f"{k}:{v}" for k, v in sorted(stats.status.items()))
    print(f"fuzz_serve ({a.tag}): {stats.cases} cases in {a.seconds:.0f} s, seed {a.seed}, {a.workers} workers; "
          f"status {codes} (500 = admin-cancelled: {stats.admin_cancelled}); no reply {stats.no_reply}; "
          f"cancelled in prefill {n_pf_cancel}")
    for f in fails:
        print(f"    FAIL: {f}")
    print(f"fuzz_serve ({a.tag}): {'ok' if not fails else 'FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
