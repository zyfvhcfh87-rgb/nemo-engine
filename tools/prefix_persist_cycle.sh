#!/usr/bin/env bash
# prefix_persist_cycle.sh -- perf-prefix-persist (item 7c) acceptance of `nemo serve` on REAL
# weights: a conversation resumed after an unload / idle unload reuses its persisted prefix.
# PARENT-RUN: one real-weight process at a time (~10-25 min, dominated by the cold prefills).
#
# One server, model.advanced.prefix_persist ON via a generated --config, the state files under
# --out (never ~/.cache), spec off, greedy (temp 0, seed 1). T1 = a long chat prompt (--prompt-chars
# of repo docs, default 60000 chars ~ 15K tokens), T2 = T1 + its reply + a short follow-up.
#   A. reference: T1 -> T2 without any unload: path / cached_tokens / ttft of T2, reply hash HA
#   B. manual cycle: reset-cache, T1, POST /admin/unload (prefix_persist save: bytes, ms; file in
#      --out, mode 0600), POST /admin/load (prefix_restore: ms; file consumed), T2: path a|b,
#      cached_tokens == A's, reply hash == HA, ttft << cold
#   C. cold control: reset-cache, unload (nothing saved), load, T2: path c, ttft = full prefill
#   D. idle cycle: reset-cache, T1, PUT idle.minutes 1, wait for idle_unload (prefix "saved"), T2
#      (autoload): path a|b, hash == HA; load_ms + restore ms vs the cold T2 prefill
#   E. warm start still restores the arena after each persisted load (status model.warm.restored)
#   F. corrupt file: T1, unload, flip one byte in the state block, load -> prefix_persist reject
#      "state hash mismatch", file removed, T2 -> path c, server healthy
#   G. SIGTERM with a cache loaded -> exit 0, an "exit" save written; the script deletes --out's
#      state files at the end (they hold the prompt token ids)
#   PASS / FAIL per check + build/prefix_persist/summary.txt.
#
# Decision rule (parent): default prefix_persist ON for serve when B, D and F pass, HA matches in
# B and D, and restore ms + load ms is < 10% of the cold T2 prefill; otherwise keep it off.
#
# Weights are never opened by this script: it only checks that the files exist and refuses to run
# otherwise. --dry-run prints the plan and the server command (no weights or binary needed).
#
# usage: tools/prefix_persist_cycle.sh [options] [-- extra nemo serve args, e.g. --slots 2 --ctx 262144]
#   --weights-dir DIR   (default <repo>/weights, else ~/nemo-engine/weights)
#   --nemo PATH         (default <repo>/build/nemo)    --backend metal|cpu (default metal)
#   --out DIR           (default <repo>/build/prefix_persist)
#   --prompt-chars N    T1 size in characters of repo docs (default 60000)
#   --idle-wait S       max seconds to wait for the idle unload (default 150)
#   --skip-idle         skip D (saves ~1.5 min)
#   --lock-file FILE    server.lock override
#   --no-lock           skip tools/realrun_lock.sh (SYNTHETIC weights only)
#   --dry-run           print the plan + command, run nothing
set -o pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NEMO="$ROOT/build/nemo"; W=""; BACKEND=metal; OUT="$ROOT/build/prefix_persist"
PROMPT_CHARS=60000; IDLE_WAIT=150; SKIP_IDLE=0; LOCK=1; DRY=0; LOCK_FILE=""
EXTRA=()
ARGV=("$@")
die() { echo "prefix_persist_cycle: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --weights-dir) W="$2"; shift ;;
    --nemo) NEMO="$2"; shift ;;
    --backend) BACKEND="$2"; shift ;;
    --out) OUT="$2"; shift ;;
    --prompt-chars) PROMPT_CHARS="$2"; shift ;;
    --idle-wait) IDLE_WAIT="$2"; shift ;;
    --skip-idle) SKIP_IDLE=1 ;;
    --lock-file) LOCK_FILE="$2"; shift ;;
    --no-lock) LOCK=0 ;;
    --dry-run) DRY=1 ;;
    --) shift; EXTRA=("$@"); break ;;
    -h|--help) sed -n '2,/^set -o/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown option '$1' (--help)" ;;
  esac
  shift
done
[ -n "$W" ] || { if [ -d "$ROOT/weights" ]; then W="$ROOT/weights"; else W="$HOME/nemo-engine/weights"; fi; }
case "$BACKEND" in metal|cpu) ;; *) die "--backend metal|cpu" ;; esac
case "$PROMPT_CHARS" in ''|*[!0-9]*) die "--prompt-chars N" ;; esac
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac
DEFAULT_DEV_DIR="$HOME/nemo-engine/.realrun.lockdir"

MISSING=""
for f in dense.bin experts.bin manifest.json params.json tekken.json; do [ -f "$W/$f" ] || MISSING="$MISSING $f"; done
if [ -n "$MISSING" ]; then
  if [ "$DRY" = 1 ]; then echo "# note: weights dir $W is missing:$MISSING (dry run: plan only)"
  else die "refusing to run: weights dir '$W' is missing:$MISSING (pass --weights-dir, or --dry-run)"; fi
fi
if [ "$DRY" != 1 ]; then
  [ -x "$NEMO" ] || die "no nemo binary at $NEMO (make -f tests/diag.mk nemo, or --nemo PATH)"
  for t in curl jq shasum python3; do command -v "$t" >/dev/null || die "needs $t"; done
fi
if [ "$LOCK" = 1 ] && [ "$DRY" = 0 ] && [ -z "${PREFIX_PERSIST_LOCKED:-}" ]; then
  echo "prefix_persist_cycle: waiting for the real-run lock ($DEFAULT_DEV_DIR) ..."
  PREFIX_PERSIST_LOCKED=1 exec "$ROOT/tools/realrun_lock.sh" "$0" "${ARGV[@]}"
fi

STATE="$OUT/prefix-state.bin"
CFG="$OUT/config.json"
TOKEN="prefix-persist-$$-$RANDOM$RANDOM"
SERVE=("$NEMO" serve --config "$CFG" --weights-dir "$W" --backend "$BACKEND" --port 0 --log-file "$OUT/serve.jsonl"
       --idle-min 0 --spec off --respect-dev-lock off)
[ -n "$LOCK_FILE" ] && SERVE+=(--lock-file "$LOCK_FILE")
[ ${#EXTRA[@]} -gt 0 ] && SERVE+=("${EXTRA[@]}")
echo "prefix_persist_cycle: weights $W, backend $BACKEND, T1 ~${PROMPT_CHARS} chars of docs/reports"
echo "  config:  {\"model\":{\"advanced\":{\"prefix_persist\":true,\"prefix_persist_file\":\"$STATE\"}}}"
echo "  server:  NEMO_ADMIN_TOKEN=<random> $(printf '%q ' "${SERVE[@]}")"
echo "  lock:    $([ "$LOCK" = 1 ] && echo "whole run under tools/realrun_lock.sh" || echo "none (--no-lock: synthetic weights only)")"
echo "  steps:   A reference | B unload/load resume | C cold control | $([ "$SKIP_IDLE" = 1 ] && echo "(D skipped)" || echo "D idle resume") | E warm | F corrupt | G SIGTERM"
echo "  out:     $OUT (state files deleted at the end)"
[ "$DRY" = 1 ] && { echo "dry run: nothing started"; exit 0; }

mkdir -p "$OUT"
rm -f "$OUT/serve.jsonl" "$OUT/serve.out" "$OUT/serve.err" "$OUT/summary.txt" "$STATE".slot*
printf '{"model":{"advanced":{"prefix_persist":true,"prefix_persist_file":"%s"}}}\n' "$STATE" > "$CFG"
# T1 / T2 chat bodies (python: JSON escaping of the docs text)
python3 -I - "$ROOT" "$PROMPT_CHARS" "$OUT" <<'EOF'
import glob, json, os, sys
root, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
text = ""
for p in sorted(glob.glob(os.path.join(root, "docs", "reports", "REPORT-*.md"))):
    with open(p, encoding="utf-8") as f:
        text += f.read() + "\n"
    if len(text) >= n:
        break
text = text[:n]
msgs = [{"role": "user", "content": "Here are engineering notes:\n\n" + text + "\n\nName the three most important risks in one sentence each."}]
json.dump({"messages": msgs, "temperature": 0, "seed": 1, "max_tokens": 48}, open(os.path.join(out, "t1.json"), "w"))
json.dump(msgs, open(os.path.join(out, "t1_msgs.json"), "w"))
EOF
PASS=0; FAIL=0
ok() { PASS=$((PASS + 1)); echo "  PASS $*"; echo "PASS $*" >> "$OUT/summary.txt"; }
bad() { FAIL=$((FAIL + 1)); echo "  FAIL $*"; echo "FAIL $*" >> "$OUT/summary.txt"; }
check() { local what="$1"; shift; if "$@"; then ok "$what"; else bad "$what"; fi; }
note() { echo "  $*"; echo "     $*" >> "$OUT/summary.txt"; }

SPID=""
cleanup() { [ -n "$SPID" ] && kill -0 "$SPID" 2>/dev/null && kill -TERM "$SPID" 2>/dev/null; rm -f "$STATE".slot* "$STATE".slot*.tmp.*; }
trap cleanup EXIT
NEMO_ADMIN_TOKEN="$TOKEN" "${SERVE[@]}" > "$OUT/serve.out" 2> "$OUT/serve.err" < /dev/null &
SPID=$!
PORT=""
for _ in $(seq 1 600); do
  PORT=$(grep -m1 '"ev":"listening"' "$OUT/serve.out" 2>/dev/null | jq -r .port 2>/dev/null)
  [ -n "$PORT" ] && [ "$PORT" != null ] && break
  kill -0 "$SPID" 2>/dev/null || { cat "$OUT/serve.err" >&2; die "the server exited"; }
  sleep 0.1
done
[ -n "$PORT" ] || die "no listening line"
U="http://127.0.0.1:$PORT"
api() { curl -sS -m 1800 -H "x-nemo-admin: $TOKEN" -H 'content-type: application/json' "$@"; }
st() { api "$U/admin/status"; }
health_state() { curl -sS -m 10 "$U/health" 2>/dev/null | jq -r .state 2>/dev/null; }
wait_state() {
  local t0; t0=$(date +%s)
  while [ $(( $(date +%s) - t0 )) -lt "$2" ]; do
    [ "$(health_state)" = "$1" ] && return 0
    kill -0 "$SPID" 2>/dev/null || return 1
    sleep 0.2
  done
  return 1
}
last_ev() { grep "\"ev\":\"$1\"" "$OUT/serve.jsonl" 2>/dev/null | tail -1; }
# t1 -> writes the reply to $OUT/r1.json; t2 -> the continuation body from r1 + follow-up
t1() { api -X POST "$U/v1/chat/completions" -d @"$OUT/t1.json" > "$OUT/r1.json"; }
make_t2() {
  jq -c --slurpfile m "$OUT/t1_msgs.json" '{messages: ($m[0] + [{role: "assistant", content: (.choices[0].message.content // ""),
      reasoning_content: (.choices[0].message.reasoning_content // null)}, {role: "user", content: "Now in one line."}]),
      temperature: 0, seed: 1, max_tokens: 32}' "$OUT/r1.json" > "$OUT/t2.json"
}
t2_hash() {
  api -X POST "$U/v1/chat/completions" -d @"$OUT/t2.json" |
    jq -j '.choices[0].message | (.reasoning_content // "") + "\u0001" + (.content // "")' | shasum -a 256 | cut -c1-16
}
req() { last_ev request | jq -r "$1"; }   # the last request event: path, cached_tokens, ttft_ms, prefill_ms
unload() { api -X POST "$U/admin/unload" > /dev/null; wait_state unloaded 600; }
load() { api -X POST "$U/admin/load" > /dev/null; wait_state ready 900; }
reset() { api -X POST "$U/admin/reset-cache" > /dev/null; }
files() { ls "$STATE".slot* 2>/dev/null | wc -l | tr -d ' '; }

echo "== A. reference (no unload)"
wait_state ready 900 || die "never became ready"
t1; make_t2
note "T1: prompt $(req .prompt_tokens) tokens, prefill $(req .prefill_ms) ms ($(req .prefill_tok_s) tok/s)"
HA=$(t2_hash)
A_PATH=$(req .path); A_CACHED=$(req .cached_tokens); A_TTFT=$(req .ttft_ms)
note "T2: path $A_PATH, cached $A_CACHED, ttft $A_TTFT ms, hash $HA"
check "A: T2 reuses the prefix (path a|b)" test "$A_PATH" = a -o "$A_PATH" = b

echo "== B. manual unload -> load -> resume"
reset; t1
unload || bad "B: unload"
SV=$(last_ev prefix_persist)
note "save: $SV"
check "B: save ok" test "$(jq -r .ok <<<"$SV")" = true
check "B: one state file, mode 600" test "$(files)" = 1 -a "$(stat -f %Lp "$STATE.slot0" 2>/dev/null)" = 600
load || bad "B: load"
note "load_ms $(st | jq .model.load_ms), restore: $(last_ev prefix_restore)"
check "B: restored 1, file consumed" test "$(last_ev prefix_restore | jq -r .restored)" = 1 -a "$(files)" = 0
check "E: warm start restored the arena" test "$(st | jq '.model.warm.restored // 0')" -gt 0
HB=$(t2_hash)
note "T2: path $(req .path), cached $(req .cached_tokens), ttft $(req .ttft_ms) ms, hash $HB"
check "B: T2 path == A ($A_PATH)" test "$(req .path)" = "$A_PATH"
check "B: T2 cached_tokens == A ($A_CACHED)" test "$(req .cached_tokens)" = "$A_CACHED"
check "B: T2 greedy hash == HA" test "$HB" = "$HA"
B_TTFT=$(req .ttft_ms)

echo "== C. cold control"
reset
unload || bad "C: unload"
check "C: nothing saved for an empty cache" test "$(files)" = 0
load || bad "C: load"
HC=$(t2_hash)
C_TTFT=$(req .ttft_ms)
note "T2 cold: path $(req .path), cached $(req .cached_tokens), ttft $C_TTFT ms, hash $HC ($([ "$HC" = "$HA" ] && echo "== HA" || echo "!= HA: chunk split differs from the reuse path, informational"))"
check "C: cold T2 path c" test "$(req .path)" = c
note "resume ttft $B_TTFT ms vs cold $C_TTFT ms"

if [ "$SKIP_IDLE" = 0 ]; then
  echo "== D. idle unload -> autoload -> resume"
  reset; t1
  api -X PUT "$U/admin/config" -d '{"idle":{"minutes":1}}' > /dev/null
  t0=$(date +%s)
  while [ $(( $(date +%s) - t0 )) -lt "$IDLE_WAIT" ] && [ "$(health_state)" != unloaded ]; do sleep 1; done
  note "$(last_ev idle_unload)"
  check "D: idle unload saved the prefix" test "$(last_ev idle_unload | jq -r .prefix)" = saved
  api -X PUT "$U/admin/config" -d '{"idle":{"minutes":0}}' > /dev/null
  HD=$(t2_hash)
  note "T2 after autoload: path $(req .path), cached $(req .cached_tokens), queue $(req .queue_ms) ms, ttft $(req .ttft_ms) ms, restore $(last_ev prefix_restore | jq -c '{restored, ms, bytes}')"
  check "D: T2 path == A ($A_PATH) and hash == HA" test "$(req .path)" = "$A_PATH" -a "$HD" = "$HA"
fi

echo "== F. corrupt state file"
t1
unload || bad "F: unload"
if [ -f "$STATE.slot0" ]; then
  python3 -I - "$STATE.slot0" <<'EOF'
import sys
p = sys.argv[1]
with open(p, "r+b") as f:
    f.seek(-4096, 2)
    b = f.read(1)
    f.seek(-4096, 2)
    f.write(bytes([b[0] ^ 0x5A]))
EOF
fi
load || bad "F: load"
check "F: rejected (state hash mismatch), file removed" test "$(last_ev prefix_persist | jq -r .error)" = "state hash mismatch" -a "$(files)" = 0
t2_hash > /dev/null
check "F: T2 runs cold (path c), server healthy" test "$(req .path)" = c -a "$(health_state)" = ready

echo "== G. SIGTERM with a cache"
kill -TERM "$SPID"; wait "$SPID"; RC=$?; SPID=""
check "G: exit 0" test "$RC" = 0
check "G: exit save written" test "$(files)" = 1
grep '"ev":"prefix_persist"' "$OUT/serve.jsonl" | grep -q '"trigger":"exit"' && ok "G: exit save event" || bad "G: exit save event"
rm -f "$STATE".slot*
echo "== $PASS passed, $FAIL failed (summary: $OUT/summary.txt)"
[ "$FAIL" = 0 ]
