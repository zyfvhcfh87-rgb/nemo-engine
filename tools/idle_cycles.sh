#!/usr/bin/env bash
# idle_cycles.sh -- P4 (docs/design-gui-app.md §3, §10.3-10.5) unload / reload behaviour of
# `nemo serve` on REAL weights. PARENT-RUN: one real-weight process at a time; ~10-20 min.
#
# What it does (one server, started with the serve defaults + any extra args after --):
#   1. load -> greedy request (temp 0, seed 1, 32 tokens) -> reference reply hash H0
#   2. N cycles (default 10) of POST /admin/unload -> POST /admin/load. After each:
#        state, unload wall ms, footprint / RSS while UNLOADED (limit --fp-limit-mb, default 500),
#        load_ms, footprint / RSS loaded, /health, warm-start entries restored, the arena snapshot
#        save of that unload (arena_warm_save events in the diag log), greedy hash == H0
#   3. idle: PUT idle.minutes 1 (live) -> wait for the idle unload (reason idle, diag
#        idle_unload) -> a STREAMING request while unloaded (headers + ': loading' keep-alives at
#        once, time to first token) -> reload -> answer; then greedy hash == H0
#   4. (--devlock) the dev real-run lock (model.respect_dev_lock): while loaded the server holds
#        the lockdir, so `REALRUN_WAIT=6 tools/realrun_lock.sh true` times out (exit 75); unload
#        releases it; a contending "bench" (tools/realrun_lock.sh sleep S, or --bench-cmd) takes it
#        and POST /admin/load fails fast (state error, reason dev_lock, the owner named); after the
#        bench the load succeeds and the hash still matches
#   5. SIGTERM -> exit 0, server.lock removed, dev lockdir released
#   PASS / FAIL per check and a summary table (build/idle_cycles/summary.txt).
#
# Locks: without --devlock the whole run goes through tools/realrun_lock.sh and the server runs
# with --respect-dev-lock off (the wrapper holds the lockdir); with --devlock the server takes it
# itself (respect on), after waiting for the lockdir to be free. server.lock is the default one
# (~/Library/Application Support/NemoEngine/server.lock): quit the NemoEngine app first (a running
# GUI server makes this one exit 4).
#
# Weights are never opened by this script: it only checks that the files exist and refuses to
# run otherwise. --dry-run prints the plan and the server command (no weights or binary needed).
#
# usage: tools/idle_cycles.sh [options] [-- extra nemo serve args, e.g. --slots 2 --ctx 262144]
#   --weights-dir DIR     (default <repo>/weights, else ~/nemo-engine/weights)
#   --nemo PATH           (default <repo>/build/nemo)   --backend metal|cpu (default metal)
#   --cycles N            (default 10)                  --fp-limit-mb N (default 500)
#   --out DIR             (default <repo>/build/idle_cycles)
#   --idle-wait S         max seconds to wait for the idle unload (default 150)
#   --idle-min M          idle period of step 3 (default 1 = idle.minutes 1 via PUT; a fraction
#                         >= 0.016 is passed as --idle-min at start instead: synthetic runs)
#   --devlock             step 4 (see above)            --bench-cmd "CMD"  contender (default "sleep 20")
#   --lock-file FILE      server.lock override          --dev-lock-dir DIR lockdir override (the
#                         contender then uses the same mkdir + owner protocol inline)
#   --no-lock             skip tools/realrun_lock.sh (SYNTHETIC weights only)
#   --dry-run             print the plan + command, run nothing
set -o pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NEMO="$ROOT/build/nemo"; W=""; BACKEND=metal; OUT="$ROOT/build/idle_cycles"
CYCLES=10; FP_LIMIT_MB=500; IDLE_WAIT=150; IDLE_MIN=1; DEVLOCK=0; BENCH_CMD="sleep 20"; LOCK=1; DRY=0
LOCK_FILE=""; DEV_DIR=""
EXTRA=()
ARGV=("$@")
die() { echo "idle_cycles: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --weights-dir) W="$2"; shift ;;
    --nemo) NEMO="$2"; shift ;;
    --backend) BACKEND="$2"; shift ;;
    --cycles) CYCLES="$2"; shift ;;
    --fp-limit-mb) FP_LIMIT_MB="$2"; shift ;;
    --out) OUT="$2"; shift ;;
    --idle-wait) IDLE_WAIT="$2"; shift ;;
    --idle-min) IDLE_MIN="$2"; shift ;;
    --devlock) DEVLOCK=1 ;;
    --bench-cmd) BENCH_CMD="$2"; shift ;;
    --lock-file) LOCK_FILE="$2"; shift ;;
    --dev-lock-dir) DEV_DIR="$2"; shift ;;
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
case "$CYCLES" in ''|*[!0-9]*) die "--cycles N" ;; esac
DEFAULT_DEV_DIR="$HOME/nemo-engine/.realrun.lockdir"
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac
[ -n "$DEV_DIR" ] || DEV_DIR="$DEFAULT_DEV_DIR"

# ---- refuse without weights (existence only: nothing under the weights dir is read here) ----
MISSING=""
for f in dense.bin experts.bin manifest.json params.json tekken.json; do [ -f "$W/$f" ] || MISSING="$MISSING $f"; done
if [ -n "$MISSING" ]; then
  if [ "$DRY" = 1 ]; then echo "# note: weights dir $W is missing:$MISSING (dry run: plan only)"
  else die "refusing to run: weights dir '$W' is missing:$MISSING (pass --weights-dir, or --dry-run)"; fi
fi
if [ "$DRY" != 1 ]; then
  [ -x "$NEMO" ] || die "no nemo binary at $NEMO (make -f tests/diag.mk nemo, or --nemo PATH)"
  for t in curl jq shasum; do command -v "$t" >/dev/null || die "needs $t"; done
fi

# ---- the lock wrapper: re-run this script under tools/realrun_lock.sh (not in --devlock mode,
# where the server itself holds the lockdir while loaded) ----
if [ "$LOCK" = 1 ] && [ "$DEVLOCK" = 0 ] && [ "$DRY" = 0 ] && [ -z "${IDLE_CYCLES_LOCKED:-}" ]; then
  echo "idle_cycles: waiting for the real-run lock ($DEFAULT_DEV_DIR) ..."
  IDLE_CYCLES_LOCKED=1 exec "$ROOT/tools/realrun_lock.sh" "$0" "${ARGV[@]}"
fi

TOKEN="idle-cycles-$$-$RANDOM$RANDOM"
# whole minutes go in by PUT idle.minutes at step 3 (the GUI's path); a fraction only as a flag,
# so the start value is 0 (off) during the cycles either way
case "$IDLE_MIN" in *.*) IDLE_FLAG="$IDLE_MIN"; IDLE_PUT="" ;; *) IDLE_FLAG=0; IDLE_PUT="$IDLE_MIN" ;; esac
SERVE=("$NEMO" serve --weights-dir "$W" --backend "$BACKEND" --port 0 --log-file "$OUT/serve.jsonl" --idle-min "$IDLE_FLAG")
if [ "$DEVLOCK" = 1 ]; then SERVE+=(--respect-dev-lock on --dev-lock-dir "$DEV_DIR")
elif [ "$LOCK" = 1 ]; then SERVE+=(--respect-dev-lock off)   # the realrun_lock.sh wrapper holds it
else SERVE+=(--respect-dev-lock off); fi
[ -n "$LOCK_FILE" ] && SERVE+=(--lock-file "$LOCK_FILE")
[ ${#EXTRA[@]} -gt 0 ] && SERVE+=("${EXTRA[@]}")
EFFECTIVE_LOCK_FILE="${LOCK_FILE:-${NEMO_LOCK_FILE:-$HOME/Library/Application Support/NemoEngine/server.lock}}"

echo "idle_cycles: weights $W, backend $BACKEND, $CYCLES cycles, footprint limit ${FP_LIMIT_MB} MB after unload"
echo "  server:    NEMO_ADMIN_TOKEN=<random> $(printf '%q ' "${SERVE[@]}")"
echo "  lock:      $([ "$DEVLOCK" = 1 ] && echo "server holds $DEV_DIR while loaded (--devlock)" || { [ "$LOCK" = 1 ] && echo "whole run under tools/realrun_lock.sh" || echo "none (--no-lock: synthetic weights only)"; })"
echo "  server.lock: $EFFECTIVE_LOCK_FILE"
echo "  steps:     load + H0 | ${CYCLES}x unload/load (+hash, footprint, snapshot) | idle unload -> stream -> reload |$([ "$DEVLOCK" = 1 ] && echo " dev lock vs '$BENCH_CMD' |") SIGTERM"
echo "  out:       $OUT"
[ "$DRY" = 1 ] && { echo "dry run: nothing started"; exit 0; }

mkdir -p "$OUT"
rm -f "$OUT/serve.jsonl" "$OUT/serve.out" "$OUT/serve.err" "$OUT/summary.txt"
PASS=0; FAIL=0
ok() { PASS=$((PASS + 1)); echo "  PASS $*"; echo "PASS $*" >> "$OUT/summary.txt"; }
bad() { FAIL=$((FAIL + 1)); echo "  FAIL $*"; echo "FAIL $*" >> "$OUT/summary.txt"; }
check() { local what="$1"; shift; if "$@"; then ok "$what"; else bad "$what"; fi; }
has() { grep -q -- "$2" <<<"$1"; }   # has TEXT PATTERN
mb() { awk -v b="${1:-0}" 'BEGIN { printf "%.0f", b / 1048576 }'; }
now_ms() { perl -MTime::HiRes=time -e 'printf "%d\n", time * 1000'; }

SPID=""
cleanup() { [ -n "$SPID" ] && kill -0 "$SPID" 2>/dev/null && kill -TERM "$SPID" 2>/dev/null; }
trap cleanup EXIT

if [ "$DEVLOCK" = 1 ]; then
  for i in $(seq 1 600); do [ -d "$DEV_DIR" ] || break; [ "$i" = 1 ] && echo "waiting for $DEV_DIR to be free (owner: $(cat "$DEV_DIR/owner" 2>/dev/null))"; sleep 3; done
  [ -d "$DEV_DIR" ] && die "the dev lock $DEV_DIR is still held"
fi

NEMO_ADMIN_TOKEN="$TOKEN" "${SERVE[@]}" > "$OUT/serve.out" 2> "$OUT/serve.err" < /dev/null &
SPID=$!
PORT=""
for _ in $(seq 1 600); do
  PORT=$(grep -m1 '"ev":"listening"' "$OUT/serve.out" 2>/dev/null | jq -r .port 2>/dev/null)
  [ -n "$PORT" ] && [ "$PORT" != null ] && break
  kill -0 "$SPID" 2>/dev/null || { cat "$OUT/serve.err" >&2; die "the server exited (rc $(wait "$SPID"; echo $?))"; }
  sleep 0.1
done
[ -n "$PORT" ] || die "no listening line"
U="http://127.0.0.1:$PORT"
echo "server pid $SPID, port $PORT"

api() { curl -sS -m 900 -H "x-nemo-admin: $TOKEN" -H 'content-type: application/json' "$@"; }
st() { api "$U/admin/status"; }
health_state() { curl -sS -m 10 "$U/health" 2>/dev/null | jq -r .state 2>/dev/null; }
wait_state() {   # wait_state STATE SECONDS
  local t0; t0=$(date +%s)
  while [ $(( $(date +%s) - t0 )) -lt "$2" ]; do
    [ "$(health_state)" = "$1" ] && return 0
    kill -0 "$SPID" 2>/dev/null || return 1
    sleep 0.2
  done
  return 1
}
GREEDY='{"messages":[{"role":"user","content":"Write one sentence about the sea."}],"temperature":0,"seed":1,"max_tokens":32}'
greedy_hash() {
  api -X POST "$U/v1/chat/completions" -d "$GREEDY" |
    jq -j '.choices[0].message | (.reasoning_content // "") + "\u0001" + (.content // "")' | shasum -a 256 | cut -c1-16
}
nev() { grep -c "\"ev\":\"$1\"" "$OUT/serve.jsonl" 2>/dev/null || true; }
last_ev() { grep "\"ev\":\"$1\"" "$OUT/serve.jsonl" 2>/dev/null | tail -1; }

echo "== 1. load"
wait_state ready 900 || { tail -5 "$OUT/serve.err"; die "never became ready"; }
S0=$(st)
echo "  load_ms $(jq .model.load_ms <<<"$S0"), footprint $(mb "$(jq .memory.footprint <<<"$S0")") MB, rss $(mb "$(jq .memory.rss <<<"$S0")") MB, warm restored $(jq .model.warm.restored <<<"$S0"), slots $(jq .model.slots <<<"$S0")"
H0=$(greedy_hash)
echo "  H0 $H0"
check "server.lock names this server" test "$(jq .pid "$EFFECTIVE_LOCK_FILE" 2>/dev/null)" = "$SPID"

echo "== 2. $CYCLES unload/load cycles"
printf '  %-5s %9s %12s %8s %9s %10s %8s %9s %10s %-6s %s\n' cycle unload_ms fp_unld_MB rss_MB load_ms fp_load_MB rss_MB restored snapshot health hash | tee -a "$OUT/summary.txt"
for c in $(seq 1 "$CYCLES"); do
  saves0=$(grep '"ev":"arena_warm_save"' "$OUT/serve.jsonl" | grep -c '"trigger":"unload"' || true)
  t0=$(now_ms)
  api -X POST "$U/admin/unload" > /dev/null
  wait_state unloaded 300 || bad "cycle $c: unload"
  t1=$(now_ms)
  sleep 1   # let the allocator return pages
  SU=$(st)
  saves1=$(grep '"ev":"arena_warm_save"' "$OUT/serve.jsonl" | grep -c '"trigger":"unload"' || true)
  snap=$([ "$saves1" -gt "$saves0" ] && echo saved || echo none)
  api -X POST "$U/admin/load" > /dev/null
  wait_state ready 900 || bad "cycle $c: load"
  SL=$(st)
  H=$(greedy_hash)
  hs=$(health_state)
  fpu=$(mb "$(jq .memory.footprint <<<"$SU")")
  printf '  %-5s %9s %12s %8s %9s %10s %8s %9s %10s %-6s %s\n' "$c" "$((t1 - t0))" "$fpu" "$(mb "$(jq .memory.rss <<<"$SU")")" \
    "$(jq -r '.model.load_ms | floor' <<<"$SL")" "$(mb "$(jq .memory.footprint <<<"$SL")")" "$(mb "$(jq .memory.rss <<<"$SL")")" \
    "$(jq .model.warm.restored <<<"$SL")" "$snap" "$hs" "$([ "$H" = "$H0" ] && echo "= H0" || echo "$H != H0")" | tee -a "$OUT/summary.txt"
  [ "$fpu" -lt "$FP_LIMIT_MB" ] || bad "cycle $c: footprint after unload ${fpu} MB >= ${FP_LIMIT_MB} MB"
  [ "$H" = "$H0" ] || bad "cycle $c: greedy hash $H != $H0"
  [ "$hs" = ready ] || bad "cycle $c: /health state $hs"
done
check "$CYCLES cycles: no failures above" test "$FAIL" = 0

echo "== 3. idle unload -> streaming request -> reload -> answer"
if [ -n "$IDLE_PUT" ]; then
  api -X PUT "$U/admin/config" -d "{\"idle\":{\"minutes\":$IDLE_PUT}}" | jq -c '{applied, errors}'
else   # a fractional idle period (synthetic runs): restart-free path = the flag given at start
  echo "  (fractional --idle-min $IDLE_FLAG: set at start)"
fi
t0=$(date +%s)
if wait_state unloaded "$IDLE_WAIT"; then
  SI=$(st)
  echo "  idle unload after $(( $(date +%s) - t0 )) s: reason $(jq -r .reason <<<"$SI"), footprint $(mb "$(jq .memory.footprint <<<"$SI")") MB"
  echo "  $(last_ev idle_unload)"
  check "idle unload (reason idle)" test "$(jq -r .reason <<<"$SI")" = idle
  check "idle_unload diag event" test "$(nev idle_unload)" -ge 1
  check "footprint after the idle unload < ${FP_LIMIT_MB} MB" test "$(mb "$(jq .memory.footprint <<<"$SI")")" -lt "$FP_LIMIT_MB"
  check "idle.unload_at null while unloaded" test "$(jq -r .idle.unload_at <<<"$SI")" = null
  t0=$(now_ms)
  curl -sS -N -m 900 -H 'content-type: application/json' "$U/v1/chat/completions" \
    -d '{"messages":[{"role":"user","content":"Say hello."}],"temperature":0,"max_tokens":16,"stream":true}' |
    while IFS= read -r line; do printf '%s %s\n' "$(now_ms)" "$line"; done > "$OUT/idle_stream.txt"
  first_ka=$(grep -m1 ': loading' "$OUT/idle_stream.txt" | cut -d' ' -f1)
  first_tok=$(grep -m1 -E '"(reasoning_)?content":"[^"]' "$OUT/idle_stream.txt" | cut -d' ' -f1)
  kas=$(grep -c ': loading' "$OUT/idle_stream.txt" || true)
  echo "  stream: first ': loading' after $(( ${first_ka:-t0} - t0 )) ms, $kas keep-alives, first token after $(( ${first_tok:-t0} - t0 )) ms"
  check "stream got ': loading' keep-alives while the model loaded" test "$kas" -ge 1
  check "stream finished ([DONE])" grep -q 'data: \[DONE\]' "$OUT/idle_stream.txt"
  echo "  $(last_ev model_load)"
  check "model_load trigger request" has "$(last_ev model_load)" '"trigger":"request"'
  check "greedy hash after the idle reload == H0" test "$(greedy_hash)" = "$H0"
else
  bad "no idle unload within $IDLE_WAIT s"
fi
api -X PUT "$U/admin/config" -d '{"idle":{"minutes":0}}' > /dev/null

if [ "$DEVLOCK" = 1 ]; then
  echo "== 4. dev lock ($DEV_DIR)"
  [ "$(health_state)" = ready ] || { api -X POST "$U/admin/load" > /dev/null; wait_state ready 900; }
  SD=$(st)
  echo "  held $(jq .dev_lock.held <<<"$SD"), owner $(jq -r .dev_lock.owner <<<"$SD")"
  check "loaded server holds the dev lock" test "$(jq .dev_lock.held <<<"$SD")" = true
  if [ "$DEV_DIR" = "$DEFAULT_DEV_DIR" ]; then
    REALRUN_WAIT=6 "$ROOT/tools/realrun_lock.sh" true 2>/dev/null; rc=$?
    check "a real run waits for the server (realrun_lock.sh times out: exit $rc)" test "$rc" = 75
  fi
  api -X POST "$U/admin/unload" > /dev/null
  wait_state unloaded 300
  check "unload released the lockdir" test ! -d "$DEV_DIR"
  # the contending bench: realrun_lock.sh on the default dir, the same protocol inline otherwise
  if [ "$DEV_DIR" = "$DEFAULT_DEV_DIR" ]; then
    "$ROOT/tools/realrun_lock.sh" sh -c "$BENCH_CMD" > "$OUT/bench.out" 2>&1 &
  else
    # (bash 3.2 has no $BASHPID: the subshell's pid is the parent of an exec'd sh)
    ( mkdir "$DEV_DIR" && printf '%s pid=%s %s\n' "$(date '+%H:%M:%S')" "$(exec sh -c 'echo $PPID')" "bench ($BENCH_CMD)" > "$DEV_DIR/owner" &&
      sh -c "$BENCH_CMD"; rm -rf "$DEV_DIR" ) > "$OUT/bench.out" 2>&1 &
  fi
  BPID=$!
  for _ in $(seq 1 100); do [ -s "$DEV_DIR/owner" ] && break; sleep 0.1; done
  t0=$(now_ms)
  api -X POST "$U/admin/load" > /dev/null
  wait_state error 60
  t1=$(now_ms)
  SE=$(st)
  echo "  load with the bench running: $(jq -r .state <<<"$SE") after $((t1 - t0)) ms, reason $(jq -r .reason <<<"$SE")"
  echo "  model.error: $(jq -r .model.error <<<"$SE")"
  check "load refused fast while the bench holds the lock (reason dev_lock)" test "$(jq -r .reason <<<"$SE")" = dev_lock
  check "the refusal names the owner" has "$(jq -r .model.error <<<"$SE")" 'dev lock held by'

  code=$(curl -sS -o /dev/null -w '%{http_code}' -m 60 -H 'content-type: application/json' "$U/v1/chat/completions" -d "$GREEDY")
  check "requests get 503 meanwhile ($code)" test "$code" = 503
  wait "$BPID"
  api -X POST "$U/admin/load" > /dev/null
  wait_state ready 900
  check "loads after the bench (holds the lock again)" test "$(st | jq .dev_lock.held)" = true
  check "greedy hash == H0 after the dev-lock round" test "$(greedy_hash)" = "$H0"
fi

echo "== 5. SIGTERM"
kill -TERM "$SPID"
wait "$SPID"; rc=$?
SPID=""
check "SIGTERM -> exit 0 ($rc)" test "$rc" = 0
check "server.lock removed" test ! -e "$EFFECTIVE_LOCK_FILE"
[ "$DEVLOCK" = 1 ] && check "dev lockdir released" test ! -d "$DEV_DIR"
echo "summary: $PASS passed, $FAIL failed (table + checks in $OUT/summary.txt, diag log $OUT/serve.jsonl)"
[ "$FAIL" = 0 ]
