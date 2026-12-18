#!/usr/bin/env python3
"""Serve overhead vs `nemo chat`, and SSE per-step timing, on a SYNTHETIC model (never real
weights). Stdlib only. Numbers for REPORT-serve.md; not a pass/fail test.

usage: serve_perf.py --nemo BUILD/nemo --model DIR [--backend cpu|metal] [--tokens N] [--reps R]
       serve_perf.py --nemo BUILD/nemo --model DIR --cycles N     (load / unload footprint cycles)
"""
import argparse
import json
import os
import statistics
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

ARGS = None


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = min(len(xs) - 1, max(0, int(round(p / 100.0 * (len(xs) - 1)))))
    return xs[k]


def common():
    return ["--weights-dir", ARGS.model, "--backend", ARGS.backend, "--ctx", "4096", "--arena-mb", str(ARGS.arena_mb),
            "--chunk", "16", "--arena-warm", "off"]


def chat_baseline(prompt):
    log = os.path.join(ARGS.tmp, "chat.jsonl")
    t0 = time.time()
    p = subprocess.run([ARGS.nemo, "chat", *common(), "--temp", "0", "--max-tokens", str(ARGS.tokens), "--log-file", log],
                       input=prompt + "\n", capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    s = json.loads(p.stdout.strip().splitlines()[-1])
    evs = [json.loads(l) for l in open(log, encoding="utf-8") if l.strip()]
    steps = [e["us"] for e in evs if e["ev"] == "token"]
    return {"generated": s["generated_tokens"], "decode_tok_s": s["decode_tok_s"], "ttft_ms": s["ttft_ms"],
            "step_us_p50": pct(steps, 50), "step_us_p99": pct(steps, 99), "wall_s": time.time() - t0}


class Server:
    def __init__(self):
        self.log = os.path.join(ARGS.tmp, "serve.jsonl")
        # P4: private server.lock + dev lockdir (never the app's / the repo's real ones)
        env = dict(os.environ, NEMO_ADMIN_TOKEN="perf", NEMO_LOCK_FILE=os.path.join(ARGS.tmp, "server.lock"),
                   NEMO_DEV_LOCK_DIR=os.path.join(ARGS.tmp, "devlock.lockdir"))
        self.p = subprocess.Popen([ARGS.nemo, "serve", *common(), "--port", "0", "--log-file", self.log],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
        line = self.p.stdout.readline()
        self.port = json.loads(line)["port"]
        threading.Thread(target=lambda: [None for _ in self.p.stdout], daemon=True).start()
        while True:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health") as r:
                    if json.loads(r.read())["state"] == "ready":
                        break
            except OSError:
                pass
            time.sleep(0.05)

    def post(self, path, body):
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps(body).encode(),
                                   headers={"content-type": "application/json"}, method="POST")
        with urllib.request.urlopen(r, timeout=600) as resp:
            return json.loads(resp.read())

    def stream(self, body):
        """Client-side arrival time of every SSE data frame (seconds, monotonic)."""
        data = json.dumps(dict(body, stream=True)).encode()
        s = socket.create_connection(("127.0.0.1", self.port), timeout=600)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        t_send = time.perf_counter()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                  b"Connection: close\r\nContent-Length: %d\r\n\r\n" % len(data) + data)
        arrivals, buf = [], b""
        while True:
            c = s.recv(65536)
            if not c:
                break
            now = time.perf_counter()
            arrivals.extend([now] * c.count(b"data: "))
            buf += c
        s.close()
        return t_send, arrivals, buf

    def request_events(self):
        return [json.loads(l) for l in open(self.log, encoding="utf-8") if l.strip() and '"ev":"request"' in l]

    def admin(self, method, path, body=None):
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", method=method,
                                   data=json.dumps(body).encode() if body is not None else None,
                                   headers={"x-nemo-admin": "perf", "content-type": "application/json"})
        with urllib.request.urlopen(r, timeout=600) as resp:
            return json.loads(resp.read())

    def wait_state(self, st):
        while self.admin("GET", "/admin/status")["state"] != st:
            time.sleep(0.02)

    def stop(self):
        self.p.terminate()
        self.p.wait(60)


def cycles(n):
    """/admin/unload -> /admin/load n times: footprint loaded / unloaded (design §3 acceptance shape)."""
    S = Server()
    try:
        for i in range(n):
            S.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20, "temperature": 0})
            loaded = S.admin("GET", "/admin/status")["memory"]["footprint"]
            t0 = time.perf_counter()
            S.admin("POST", "/admin/unload", {})
            S.wait_state("unloaded")
            tu = time.perf_counter() - t0
            un = S.admin("GET", "/admin/status")["memory"]["footprint"]
            t0 = time.perf_counter()
            S.admin("POST", "/admin/load", {})
            S.wait_state("ready")
            tl = time.perf_counter() - t0
            print(f"cycle {i}: footprint loaded {loaded / 1e6:8.1f} MB  unloaded {un / 1e6:8.1f} MB  "
                  f"unload {tu * 1e3:7.1f} ms  load {tl * 1e3:7.1f} ms", flush=True)
    finally:
        S.stop()


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemo", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--arena-mb", type=int, default=1)
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cycles", type=int, default=0)
    ARGS = ap.parse_args()
    ARGS.tmp = tempfile.mkdtemp(prefix="serve_perf_")
    if ARGS.cycles:
        return cycles(ARGS.cycles)
    prompt = "Write a long story about a fox who learns to sail."
    chats = [chat_baseline(prompt) for _ in range(ARGS.reps)]
    S = Server()
    try:
        body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": ARGS.tokens}
        nonstream, streams = [], []
        for _ in range(ARGS.reps):
            j = S.post("/v1/chat/completions", body)
            nonstream.append(j)
        gaps, first, spans, frames = [], [], [], []
        for _ in range(ARGS.reps):
            t_send, arr, _ = S.stream(body)
            first.append((arr[1] - t_send) * 1e3 if len(arr) > 1 else float("nan"))   # [0] = role chunk
            content = arr[1:-1]   # drop the role chunk and [DONE]; the finish chunk is last
            gaps += [(b - a) * 1e6 for a, b in zip(content, content[1:])]
            spans.append((content[-1] - t_send) * 1e3)   # send -> finish chunk received
            frames.append(len(content) - 1)
        evs = S.request_events()
        # a tiny request: HTTP + JSON + admission + 1 token
        t = []
        for _ in range(20):
            t0 = time.perf_counter()
            S.post("/v1/chat/completions", dict(body, max_tokens=1))
            t.append((time.perf_counter() - t0) * 1e3)
        tiny_ev = S.request_events()[-20:]
    finally:
        S.stop()
    med = statistics.median
    print(f"backend {ARGS.backend}, {ARGS.tokens} tokens, {ARGS.reps} reps (synthetic model)")
    print(f"chat  : decode {med([c['decode_tok_s'] for c in chats]):9.1f} tok/s  step p50 {med([c['step_us_p50'] for c in chats]):7.0f} us"
          f"  p99 {med([c['step_us_p99'] for c in chats]):7.0f} us  generated {chats[0]['generated']}")
    ns_ev = evs[:ARGS.reps]
    st_ev = evs[ARGS.reps:2 * ARGS.reps]
    print(f"serve : decode {med([e['decode_tok_s'] for e in ns_ev]):9.1f} tok/s (non-stream)  "
          f"{med([e['decode_tok_s'] for e in st_ev]):9.1f} tok/s (stream)  generated {ns_ev[0]['generated']}")
    hu = [e["host_us"] / max(1, e["generated"]) for e in evs[:2 * ARGS.reps]]
    print(f"serve : host-side text/channel work {med(hu):6.2f} us/token (OutputStream + delta queue, engine thread)")
    print(f"SSE   : inter-frame gap p50 {pct(gaps, 50):7.0f} us  p90 {pct(gaps, 90):7.0f} us  p99 {pct(gaps, 99):7.0f} us"
          f"  ({len(gaps)} gaps)")
    print(f"SSE   : {med(frames)} content frames for {st_ev[0]['generated']} tokens (hidden control ids / split UTF-8 emit nothing)")
    print(f"SSE   : first visible-text frame after send {med(first):7.2f} ms (ttft engine {med([e['ttft_ms'] for e in st_ev]):.2f} ms)")
    print(f"SSE   : send -> finish chunk at the client {med(spans):8.2f} ms vs engine request total {med([e['total_ms'] for e in st_ev]):8.2f} ms"
          f" (delivery tail {med(spans) - med([e['total_ms'] for e in st_ev]):.2f} ms)")
    print(f"tiny  : 1-token request round trip p50 {pct(t, 50):6.2f} ms  p90 {pct(t, 90):6.2f} ms"
          f"  (engine total p50 {med([e['total_ms'] for e in tiny_ev]):.2f} ms, path {tiny_ev[-1]['path']})")


if __name__ == "__main__":
    sys.exit(main())
