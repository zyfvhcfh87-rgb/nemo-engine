#!/usr/bin/env bash
# Headless GUI smoke (docs/design-gui-app.md P3): NemoKit.ServerProcess + AdminClient + the §1
# state machine driving `nemo serve` on SYNTHETIC models (build/diag_synth): start → ready →
# /admin/status → /admin/events → 1-token chat → PUT /admin/config → unload/load → graceful stop;
# lazy start + POST /admin/shutdown; port busy (exit 3); missing weights (exit 1); a failed load +
# retry; orphan adoption (P4: a fixture server.lock in front of a running server → scan → adopt →
# memory-pressure unload → load → stop as Quit does; stale lock cleanup; "Stop it"); and the
# assembled bundle (Contents/Helpers/nemo + Contents/Resources kernels on the metal synthetic
# model). P5 (§11): the update check end to end — the app binary's `--update-check-json` diagnostic
# mode against tests/update_fixture.py, a local stand-in for the GitHub API (never GitHub itself).
# The spawned servers get HOME=<scratch>/home, so a P4 server's server.lock and dev lock
# stay in the scratch tree. No display needed; the GUI app itself is never launched (with default settings it
# would load the real weights — that is the parent's manual pass). Nothing opens weights/**,
# the real tekken.json / params.json / manifest.json or ~/Downloads/**; warm start stays off.
#
# usage: tests/gui_smoke.sh             scripts/build_gui.sh --check (build + swift test + this smoke)
#        tests/gui_smoke.sh --run-only  just the smoke (needs build/nemo; uses build/NemoEngine.app if present)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build"

if [ "${1:-}" != "--run-only" ]; then
  exec "$ROOT/scripts/build_gui.sh" --check
fi

make -s -f "$ROOT/tests/diag.mk" nemo diag-synth
swift build -c release --package-path "$ROOT/gui" --product nemo-gui-smoke >/dev/null
SMOKE="$(swift build -c release --package-path "$ROOT/gui" --show-bin-path)/nemo-gui-smoke"
SCR="$BUILD/gui_smoke"
rm -rf "$SCR"
mkdir -p "$SCR/run"
"$BUILD/diag_synth" cpu "$SCR/cpu" >/dev/null
EXTRA=()
if [ -d "$BUILD/NemoEngine.app" ]; then
  "$BUILD/diag_synth" metal "$SCR/metal" >/dev/null
  EXTRA=(--app "$BUILD/NemoEngine.app" --metal-model "$SCR/metal")
else
  echo "(no build/NemoEngine.app: bundle case skipped — run scripts/build_gui.sh first)"
fi
"$SMOKE" --nemo "$BUILD/nemo" --model "$SCR/cpu" --scratch "$SCR/run" ${EXTRA[@]+"${EXTRA[@]}"}

# ---- P5 update check (design §11), end to end through the real URLSession + host allowlist:
#   newer main commit → available, 3 commits behind, notify; the app's own commit → up to date;
#   releases/latest 404 → no releases; a redirect off GitHub → blocked (error, silent when automatic);
#   a non-loopback base-URL override → usage error (exit 2) without any request; request headers.
# Uses build/NemoEngine.app (its own Info.plist: VERSION, NemoBuildCommit, NemoSourceRoot) when present,
# else nemo-gui-smoke with the same NemoKit code and the commit passed explicitly.
UPD="$SCR/update"
mkdir -p "$UPD"
VERSION="$(tr -d '[:space:]' < "$ROOT/VERSION")"
if [ -x "$BUILD/NemoEngine.app/Contents/MacOS/NemoEngine" ]; then
  CHECKER=("$BUILD/NemoEngine.app/Contents/MacOS/NemoEngine" --update-check-json)
  COMMIT="$(plutil -extract NemoBuildCommit raw "$BUILD/NemoEngine.app/Contents/Info.plist")"
  SRCROOT="$(plutil -extract NemoSourceRoot raw "$BUILD/NemoEngine.app/Contents/Info.plist")"
else
  COMMIT="$(git -C "$ROOT" rev-parse --short HEAD)"
  SRCROOT=""
  CHECKER=("$SMOKE" --update-check-json --build-version "$VERSION" --build-commit "$COMMIT")
fi
FULL="$(git -C "$ROOT" rev-parse "${COMMIT%-dirty}")"
NEW="0123456789abcdef0123456789abcdef01234567"
python3 -I "$ROOT/tests/update_fixture.py" --new-sha "$NEW" --same-sha "$FULL" --behind 3 \
  --port-file "$UPD/port" --log "$UPD/requests.jsonl" --max-seconds 120 &
FIXTURE=$!
trap 'kill $FIXTURE 2>/dev/null || true' EXIT
for _ in $(seq 100); do [ -s "$UPD/port" ] && break; sleep 0.1; done
BASE="http://127.0.0.1:$(cat "$UPD/port")"
"${CHECKER[@]}" --update-base-url "$BASE/newer" > "$UPD/newer.json"
"${CHECKER[@]}" --update-base-url "$BASE/same" > "$UPD/same.json"
"${CHECKER[@]}" --update-base-url "$BASE/releases" --update-channel releases > "$UPD/releases.json"
"${CHECKER[@]}" --update-base-url "$BASE/redirect" > "$UPD/redirect.json"
set +e
"${CHECKER[@]}" --update-base-url "https://example.com" > "$UPD/remote.json"
echo "$?" > "$UPD/remote.rc"
set -e
kill "$FIXTURE" 2>/dev/null || true
wait "$FIXTURE" 2>/dev/null || true
trap - EXIT
python3 -I - "$UPD" "$NEW" "$VERSION" "$COMMIT" "$SRCROOT" "$ROOT" <<'PY'
import json, os, sys
d, new, version, commit, srcroot, root = sys.argv[1:7]
checks = failed = 0
def check(ok, what):
    global checks, failed
    checks += 1
    if not ok:
        failed += 1
        print("    CHECK FAILED: " + what)
def load(n):
    with open(os.path.join(d, n)) as f:
        line = f.read().strip()
    print("    %-14s %s" % (n, line))
    return json.loads(line)
n = load("newer.json")
check(n["result"] == "available" and n["key"] == new, "newer main commit -> available (%s)" % n.get("result"))
check(n.get("behind") == 3 and len(n.get("titles", [])) == 3, "behind count + commit titles from compare")
check(n["auto"]["badge"] == "Update available — 3 commits behind", "badge text")
check(n["auto"]["notify"] == (not commit.endswith("-dirty")), "automatic check notifies (not for a dirty build)")
check(n["build"]["version"] == version and n["build"]["commit"] == commit, "build identity from Info.plist")
if srcroot:
    check(n["build"]["source_root"] == srcroot and os.path.realpath(srcroot) == os.path.realpath(root),
          "NemoSourceRoot = this checkout")
s = load("same.json")
check(s["result"] == "up_to_date" and s["dev"] is True, "the app's own commit -> up to date (dev build)")
check(s["auto"]["badge"] is None and s["auto"]["notify"] is False, "up to date: no badge, no notification")
r = load("releases.json")
check(r["result"] == "no_releases" and r["auto"]["message"] is None, "releases/latest 404 -> no releases, silent")
x = load("redirect.json")
check(x["result"] == "error" and "evil.example.com" in x["error"] and "blocked" in x["error"], "redirect off GitHub blocked")
check(x["auto"]["badge"] is None and x["auto"]["message"] is None and x["manual_message"], "error: silent when automatic, calm when manual")
with open(os.path.join(d, "remote.rc")) as f:
    check(f.read().strip() == "2", "a non-loopback --update-base-url is a usage error")
with open(os.path.join(d, "requests.jsonl")) as f:
    reqs = [json.loads(l) for l in f if l.strip()]
paths = [q["path"] for q in reqs]
check(any(p.endswith("/repos/zyfvhcfh87-rgb/nemo-engine/commits/main") for p in paths), "GET commits/main")
check(any("/compare/" in p for p in paths), "GET compare")
check(any(p.endswith("/releases/latest") for p in paths), "GET releases/latest")
check(all(q["user_agent"] == "NemoEngine/" + version for q in reqs), "User-Agent NemoEngine/<VERSION>")
check(all(q["accept"] == "application/vnd.github+json" for q in reqs), "Accept: application/vnd.github+json")
check(all(q["cookie"] is None for q in reqs), "no cookies")
check(not any("example.com" in p for p in paths), "nothing followed the redirect")
print("update-check: %d checks, %d failed" % (checks, failed))
sys.exit(1 if failed else 0)
PY
