#!/usr/bin/env python3
"""Local stand-in for the GitHub API (tests/gui_smoke.sh, design §11 update check). Never contacts
GitHub. Serves on 127.0.0.1:<ephemeral>; the first path segment picks the scenario, so one base URL
per scenario: http://127.0.0.1:PORT/<scenario>/repos/zyfvhcfh87-rgb/nemo-engine/...

  newer     commits/main -> --new-sha; compare/<x>...<new-sha> -> ahead by --behind (titles c1..cN)
  same      commits/main -> --same-sha (the app's own commit: up to date)
  releases  releases/latest -> 404 (no releases yet)
  redirect  every path -> 302 to https://evil.example.com/... (must be blocked by the allowlist)

Writes the port to --port-file once listening, logs one JSON line per request (path + the headers the
checker sends) to --log, exits after --max-seconds (default 60) or on SIGTERM.
usage: update_fixture.py --new-sha SHA --same-sha SHA --behind N --port-file F --log F
"""
import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPO = "/repos/zyfvhcfh87-rgb/nemo-engine/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-sha", required=True)
    ap.add_argument("--same-sha", required=True)
    ap.add_argument("--behind", type=int, default=3)
    ap.add_argument("--port-file", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--max-seconds", type=float, default=60)
    a = ap.parse_args()
    lock = threading.Lock()

    def commit_json(sha, msg):
        return {"sha": sha, "html_url": "https://github.com/zyfvhcfh87-rgb/nemo-engine/commit/" + sha,
                "commit": {"message": msg, "committer": {"date": "2026-12-19T12:00:00Z"}}}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            pass

        def reply(self, status, body=None, headers=None):
            data = json.dumps(body).encode() if body is not None else b""
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            with lock, open(a.log, "a") as f:
                f.write(json.dumps({"path": self.path, "user_agent": self.headers.get("User-Agent"),
                                    "accept": self.headers.get("Accept"), "cookie": self.headers.get("Cookie")}) + "\n")
            parts = self.path.split("/", 2)
            scenario = parts[1] if len(parts) > 1 else ""
            rest = "/" + parts[2] if len(parts) > 2 else "/"
            if not rest.startswith(REPO):
                return self.reply(404, {"message": "Not Found"})
            api = rest[len(REPO):]
            if scenario == "redirect":
                return self.reply(302, None, {"Location": "https://evil.example.com/" + api})
            if scenario == "newer" and api == "commits/main":
                return self.reply(200, commit_json(a.new_sha, "fixture: newest commit\n\nbody"))
            if scenario == "newer" and api.startswith("compare/") and api.endswith("..." + a.new_sha):
                commits = [{"commit": {"message": "fixture: c%d" % i}} for i in range(1, a.behind + 1)]
                return self.reply(200, {"status": "ahead", "ahead_by": a.behind, "behind_by": 0, "commits": commits})
            if scenario == "same" and api == "commits/main":
                return self.reply(200, commit_json(a.same_sha, "fixture: the app's own commit"))
            return self.reply(404, {"message": "Not Found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.daemon_threads = True
    stop = threading.Timer(a.max_seconds, srv.shutdown)
    stop.daemon = True
    stop.start()
    tmp = a.port_file + ".tmp"
    with open(tmp, "w") as f:
        f.write(str(srv.server_address[1]))
    os.replace(tmp, a.port_file)
    srv.serve_forever()
    srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
