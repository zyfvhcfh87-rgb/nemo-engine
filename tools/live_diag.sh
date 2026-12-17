#!/usr/bin/env bash
# live_diag.sh -- run the engine once with everything around it captured, for post-hoc
# diagnosis (stutter, memory pressure, contamination). Pure bash + awk; the summary is
# built by tools/diag_summary.py (python stdlib only).
#
#   tools/live_diag.sh --weights-dir DIR [options] [-- extra nemo args]
#
# options:
#   --weights-dir DIR     converted weights (default: $NEMO_WEIGHTS_DIR or <repo>/weights)
#   --mode bench|chat     (default bench)
#   --tokens N            bench: generated tokens (default 256)
#   --prompt T            bench: prompt tokens (default 512)
#   --chat-prompt TEXT    chat: one user message (repeatable); /stats and /quit are appended
#   --prompt-file F       chat: stdin lines for the REPL (verbatim)
#                         (chat with neither: interactive, your terminal is the REPL)
#   --backend cpu|metal   (default metal)
#   --log-level L         nemo log level (default debug: layer + kernel events)
#   --interval S          sampling period, seconds (default 2)
#   --out DIR             parent of the run directory (default <repo>/logs)
#   --nemo PATH           engine binary (default <repo>/build/nemo, built if missing/stale)
#   --no-build            never run make
#   --rss-threshold-mb N  flag any other process above this RSS (default 2048)
#
# Output: <out>/<YYYYmmdd-HHMMSS>/
#   preflight.txt/.json   memory_pressure, swap, vm_stat, df of the weights dir, top RSS processes
#   events.jsonl          nemo event log (src/diag/log.hpp schema)
#   stdout.txt stderr.txt nemo output (also shown live)
#   summary.json          nemo exit summary
#   samples.jsonl         every --interval s: vm_stat + memory_pressure + swap + nemo RSS
#   postflight.json       the snapshot again after the run
#   harness.json          command, exit code, times, harness warnings
#   DIAGNOSTIC_SUMMARY.md the report (tools/diag_summary.py)
#
# A contaminated machine (other big processes, swap in use, low free memory) is NOT a
# reason to refuse: the harness warns loudly, records it, and runs anyway.
# Safety: only read-only probes are used (memory_pressure -Q never applies pressure; du/df
# read metadata only -- no weight file is opened by this script).
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEIGHTS="${NEMO_WEIGHTS_DIR:-$ROOT/weights}"
MODE=bench
TOKENS=256
PROMPT=512
BACKEND=metal
LOG_LEVEL=debug
INTERVAL=2
OUT="$ROOT/logs"
NEMO="$ROOT/build/nemo"
BUILD=1
RSS_MB=2048
PROMPT_FILE=""
CHAT_PROMPTS=()
EXTRA=()

die() { echo "live_diag: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --weights-dir) WEIGHTS="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --tokens) TOKENS="$2"; shift 2 ;;
    --prompt) PROMPT="$2"; shift 2 ;;
    --chat-prompt) CHAT_PROMPTS+=("$2"); shift 2 ;;
    --prompt-file) PROMPT_FILE="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --log-level) LOG_LEVEL="$2"; shift 2 ;;
    --interval) INTERVAL="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --nemo) NEMO="$2"; shift 2 ;;
    --no-build) BUILD=0; shift ;;
    --rss-threshold-mb) RSS_MB="$2"; shift 2 ;;
    -h|--help) sed -n '2,36p' "$0"; exit 0 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) die "unknown option $1 (see --help)" ;;
  esac
done
[ "$MODE" = bench ] || [ "$MODE" = chat ] || die "--mode must be bench or chat"

# ---- run directory --------------------------------------------------------------------
TS="$(date +%Y%m%d-%H%M%S)"
RUN="$OUT/$TS"
n=1
while [ -e "$RUN" ]; do n=$((n + 1)); RUN="$OUT/$TS-$n"; done
mkdir -p "$RUN" || die "cannot create $RUN"
START_ISO="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
HARNESS_WARN=()
hwarn() { HARNESS_WARN+=("$*"); printf '\033[1;33mlive_diag: WARNING: %s\033[0m\n' "$*" >&2; }

# ---- probes (shared by pre-flight, samples, post-flight) ---------------------------------
json_str() {  # JSON string literal of $1 (bash 3.2-safe)
  local s=${1//\\/\\\\}
  s=${s//\"/\\\"}
  s=${s//$'\t'/ }
  s=${s//$'\n'/\\n}
  s=${s//$'\r'/}
  printf '"%s"' "$s"
}
# Wall clock with ms resolution (perl ships with macOS; bash 3.2's date has whole seconds only).
now_wall() { perl -MTime::HiRes=time -e 'printf "%.3f", time' 2>/dev/null || date +%s; }
mem_free_pct() { memory_pressure -Q 2>/dev/null | awk -F': ' '/free percentage/ { gsub(/%/, "", $2); print $2 + 0; f = 1 } END { if (!f) print "null" }'; }
pressure_level() { sysctl -n kern.memorystatus_vm_pressure_level 2>/dev/null || echo null; }
swap_used_mb() { sysctl -n vm.swapusage 2>/dev/null | awk '{ for (i = 1; i <= NF; i++) if ($i == "used") { v = $(i + 2); gsub(/M/, "", v); print v + 0; f = 1 } } END { if (!f) print "null" }'; }
swap_total_mb() { sysctl -n vm.swapusage 2>/dev/null | awk '{ for (i = 1; i <= NF; i++) if ($i == "total") { v = $(i + 2); gsub(/M/, "", v); print v + 0; f = 1 } } END { if (!f) print "null" }'; }
page_size() { vm_stat | awk '/page size of/ { for (i = 1; i <= NF; i++) if ($i == "of") print $(i + 1) + 0 }'; }
vm_json() {   # vm_stat counters as a JSON object
  vm_stat | awk -F: '
    NR > 1 { k = $1; v = $2; gsub(/^[ \t]+|[ \t.]+$/, "", v); gsub(/"/, "", k); c[k] = v + 0 }
    END {
      printf "{\"free\":%d,\"active\":%d,\"inactive\":%d,\"speculative\":%d,\"wired\":%d,\"compressor_pages\":%d,\"stored_in_compressor\":%d,\"file_backed\":%d,\"anonymous\":%d,\"pageins\":%d,\"pageouts\":%d,\"swapins\":%d,\"swapouts\":%d,\"compressions\":%d,\"decompressions\":%d}",
        c["Pages free"], c["Pages active"], c["Pages inactive"], c["Pages speculative"], c["Pages wired down"],
        c["Pages occupied by compressor"], c["Pages stored in compressor"], c["File-backed pages"], c["Anonymous pages"],
        c["Pageins"], c["Pageouts"], c["Swapins"], c["Swapouts"], c["Compressions"], c["Decompressions"]
    }'
}
# Top resident processes, one TSV row each: pid, rss_kb, flagged(0/1), reason, command.
# Flagged: a known model-serving / heavy-ML process name (matched on the executable path and
# its first 3 args only, so a prompt text mentioning "llama" does not count) holding >= 100 MB,
# another nemo, or ANY process above --rss-threshold-mb.
HEAVY_RE='splash|ollama|macseek|llama|lm ?studio|lmstudio|mlx|hermes|vllm|koboldcpp|text-generation|comfyui|gpt4all|diffusion|whisper|exo'
procs_tsv() {
  ps -axo pid=,rss=,command= 2>/dev/null | sort -k2 -n -r | head -25 | awk -v thr="$((RSS_MB * 1024))" -v self="$$" -v re="$HEAVY_RE" '
    {
      pid = $1; rss = $2 + 0
      if (pid == self) next
      head = $3; for (i = 4; i <= 6 && i <= NF; i++) head = head " " $i
      $1 = ""; $2 = ""; cmd = substr($0, 3); if (length(cmd) > 200) cmd = substr(cmd, 1, 200)
      gsub(/\t/, " ", cmd)
      low = tolower(head); reason = ""
      if (low ~ re && rss >= 102400) reason = "known heavy model process"
      if (low ~ /build\/nemo(_san)?( |$)/ && index(cmd, "--log-file '"$RUN"'/") == 0) reason = "another nemo instance"
      if (rss > thr) reason = (reason == "" ? "" : reason "; ") "RSS > " int(thr / 1024) " MB"
      printf "%s\t%d\t%d\t%s\t%s\n", pid, rss, (reason == "" ? 0 : 1), reason, cmd
    }'
}
procs_json() {
  procs_tsv | awk -F'\t' '
    function esc(s) { gsub(/\\/, "\\\\", s); gsub(/"/, "\\\"", s); return s }
    BEGIN { printf "[" }
    { printf "%s{\"pid\":%d,\"rss_kb\":%d,\"command\":\"%s\",\"flagged\":%s,\"reason\":\"%s\"}", (NR > 1 ? "," : ""), $1, $2, esc($5), ($3 == 1 ? "true" : "false"), esc($4) }
    END { printf "]" }'
}
snapshot_json() {  # $1 = label
  local ps_sz free lvl su st
  ps_sz="$(page_size)"; free="$(mem_free_pct)"; lvl="$(pressure_level)"; su="$(swap_used_mb)"; st="$(swap_total_mb)"
  local vm; vm="$(vm_json)"
  local wired comp
  wired="$(printf '%s' "$vm" | awk -F'"wired":' '{ split($2, a, ","); print a[1] + 0 }')"
  comp="$(printf '%s' "$vm" | awk -F'"compressor_pages":' '{ split($2, a, ","); print a[1] + 0 }')"
  local df_line avail_kb wsize_kb
  df_line="$(df -k "$WEIGHTS" 2>/dev/null | awk 'NR == 2')"
  avail_kb="$(printf '%s' "$df_line" | awk '{ print $4 + 0 }')"
  wsize_kb="$(du -sk "$WEIGHTS" 2>/dev/null | awk '{ print $1 + 0 }')"
  printf '{"label":%s,"wall":%s,"mem_free_pct":%s,"pressure_level":%s,"swap":{"used_mb":%s,"total_mb":%s},"hw_memsize":%s,"page_size":%s,"wired_bytes":%s,"compressed_bytes":%s,"vm":%s,"disk":{"path":%s,"avail_gb":%s},"weights_gb":%s,"processes":%s}\n' \
    "$(json_str "$1")" "$(now_wall)" "${free:-null}" "${lvl:-null}" "${su:-null}" "${st:-null}" \
    "$(sysctl -n hw.memsize 2>/dev/null || echo null)" "${ps_sz:-16384}" \
    "$(( ${wired:-0} * ${ps_sz:-16384} ))" "$(( ${comp:-0} * ${ps_sz:-16384} ))" "$vm" \
    "$(json_str "$WEIGHTS")" "$(awk -v k="${avail_kb:-0}" 'BEGIN { printf "%.2f", k / 1048576 }')" \
    "$(awk -v k="${wsize_kb:-0}" 'BEGIN { printf "%.3f", k / 1048576 }')" "$(procs_json)"
}

# ---- build ------------------------------------------------------------------------------
if [ "$BUILD" = 1 ] && [ "$NEMO" = "$ROOT/build/nemo" ]; then
  echo "live_diag: make -f tests/diag.mk nemo (log: $RUN/build.log)" >&2
  if ! make -f "$ROOT/tests/diag.mk" nemo >"$RUN/build.log" 2>&1; then
    hwarn "engine build failed (see build.log)"
  fi
fi
[ -x "$NEMO" ] || hwarn "engine binary $NEMO missing or not executable"

# ---- pre-flight -----------------------------------------------------------------------------
echo "live_diag: pre-flight -> $RUN" >&2
{
  echo "== date"; date
  echo "== sw_vers"; sw_vers 2>/dev/null
  echo "== hw"; sysctl -n machdep.cpu.brand_string hw.memsize 2>/dev/null
  echo "== memory_pressure -Q"; memory_pressure -Q 2>&1
  echo "== vm.swapusage"; sysctl vm.swapusage 2>&1
  echo "== vm_stat"; vm_stat
  echo "== df -h $WEIGHTS"; df -h "$WEIGHTS" 2>&1
  echo "== ls -la $WEIGHTS"; ls -la "$WEIGHTS" 2>&1
  echo "== top 25 processes by RSS (KB)"; ps -axo pid,rss,command 2>/dev/null | head -1; ps -axo pid=,rss=,command= | sort -k2 -n -r | head -25
  echo "== git"; git -C "$ROOT" log --oneline -1 2>&1; git -C "$ROOT" status --short 2>&1 | head -20
} >"$RUN/preflight.txt" 2>&1
snapshot_json preflight >"$RUN/preflight.json"
PRE_FREE="$(mem_free_pct)"; PRE_SWAP="$(swap_used_mb)"
FLAGGED="$(grep -o '"flagged":true' "$RUN/preflight.json" | wc -l | tr -d ' ')"
if [ "${FLAGGED:-0}" -gt 0 ]; then
  hwarn "CONTAMINATED RUN: $FLAGGED heavy process(es) resident (listed in DIAGNOSTIC_SUMMARY.md section 2):"
  procs_tsv | awk -F'\t' '$3 == 1 { printf "    pid %-7s %8.0f MB  %-28s %s\n", $1, $2 / 1024, $4, substr($5, 1, 100) }' >&2
fi
case "$PRE_FREE" in ''|null) ;; *) [ "$PRE_FREE" -lt 30 ] && hwarn "only ${PRE_FREE}% memory free at start" ;; esac
case "$PRE_SWAP" in ''|null) ;; *) awk -v s="$PRE_SWAP" 'BEGIN { exit !(s > 1024) }' && hwarn "swap already in use at start: ${PRE_SWAP} MB" ;; esac
[ -d "$WEIGHTS" ] || hwarn "weights dir $WEIGHTS does not exist (the engine will report the error)"

# ---- sampler (background) -----------------------------------------------------------------
STOP="$RUN/.sampler.stop"
PS_SZ="$(page_size)"
HARNESS_PID=$$
sampler() {
  trap '' INT HUP
  local pid rss
  while :; do
    kill -0 "$HARNESS_PID" 2>/dev/null || break   # harness gone (even kill -9): do not orphan
    pid="$(pgrep -n -f -- "--log-file $RUN/events.jsonl" 2>/dev/null | head -1)"
    rss=null
    [ -n "$pid" ] && rss="$(ps -o rss= -p "$pid" 2>/dev/null | awk '{ print $1 + 0 }')"
    printf '{"wall":%s,"mem_free_pct":%s,"pressure_level":%s,"swap_used_mb":%s,"page_size":%s,"vm":%s,"nemo_pid":%s,"nemo_rss_kb":%s}\n' \
      "$(now_wall)" "$(mem_free_pct)" "$(pressure_level)" "$(swap_used_mb)" "${PS_SZ:-16384}" "$(vm_json)" \
      "${pid:-null}" "${rss:-null}" >>"$RUN/samples.jsonl"
    [ -e "$STOP" ] && break
    sleep "$INTERVAL"
  done
}
sampler &
SAMPLER_PID=$!
trap 'touch "$STOP" 2>/dev/null; kill "$SAMPLER_PID" 2>/dev/null' EXIT

# ---- launch --------------------------------------------------------------------------------
CMD=("$NEMO" "$MODE" --weights-dir "$WEIGHTS" --backend "$BACKEND" --log-file "$RUN/events.jsonl"
     --log-level "$LOG_LEVEL" --summary-file "$RUN/summary.json")
[ "$MODE" = bench ] && CMD+=(--tokens "$TOKENS" --prompt "$PROMPT")
[ ${#EXTRA[@]} -gt 0 ] && CMD+=("${EXTRA[@]}")
STDIN_SRC=/dev/stdin
if [ "$MODE" = chat ]; then
  if [ -n "$PROMPT_FILE" ]; then
    cp "$PROMPT_FILE" "$RUN/chat_input.txt"; STDIN_SRC="$RUN/chat_input.txt"
  elif [ ${#CHAT_PROMPTS[@]} -gt 0 ]; then
    { printf '%s\n' "${CHAT_PROMPTS[@]}"; printf '/stats\n/quit\n'; } >"$RUN/chat_input.txt"; STDIN_SRC="$RUN/chat_input.txt"
  fi
  [ "$STDIN_SRC" != /dev/stdin ] && CMD+=(--echo)
elif [ ! -t 0 ]; then
  STDIN_SRC=/dev/null
fi
printf 'live_diag: %s\n' "${CMD[*]}" >&2
INTERRUPTED=0
# Ctrl-C / kill / terminal closed: the engine stops gracefully on its own signal; the
# harness keeps going to post-flight + the report.
trap 'INTERRUPTED=1' INT TERM HUP
RC=127
if [ -x "$NEMO" ]; then
  "${CMD[@]}" <"$STDIN_SRC" > >(tee -i "$RUN/stdout.txt") 2> >(tee -i "$RUN/stderr.txt" >&2)
  RC=$?
else
  printf '{"status":"error","cmd":"%s","exit_code":127,"error":"engine binary not found: %s"}\n' "$MODE" "$NEMO" | tee "$RUN/stdout.txt" >"$RUN/summary.json"
fi
sleep 0.3   # let the tee processes drain
END_ISO="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# ---- post-flight ----------------------------------------------------------------------------
touch "$STOP"
wait "$SAMPLER_PID" 2>/dev/null
rm -f "$STOP"
snapshot_json postflight >"$RUN/postflight.json"
[ "$RC" -ne 0 ] && hwarn "engine exited with code $RC"
[ "$INTERRUPTED" = 1 ] && hwarn "run interrupted (INT/TERM/HUP)"
[ -s "$RUN/summary.json" ] || hwarn "no summary.json (crash? see stderr.txt and the last lines of events.jsonl)"
POST_SWAP="$(swap_used_mb)"
case "$PRE_SWAP$POST_SWAP" in *null*) ;; *) awk -v a="$PRE_SWAP" -v b="$POST_SWAP" 'BEGIN { exit !(b - a > 64) }' &&
  hwarn "swap grew during the run: ${PRE_SWAP} -> ${POST_SWAP} MB" ;; esac

{
  printf '{"argv":['
  i=0; for a in "${CMD[@]}"; do [ $i -gt 0 ] && printf ','; json_str "$a"; i=$((i + 1)); done
  printf '],"exit_code":%s,"interrupted":%s,"start_iso":%s,"end_iso":%s,"run_dir":%s,"interval_s":%s,"warnings":[' \
    "$RC" "$([ "$INTERRUPTED" = 1 ] && echo true || echo false)" "$(json_str "$START_ISO")" "$(json_str "$END_ISO")" \
    "$(json_str "$RUN")" "$INTERVAL"
  i=0; for w in ${HARNESS_WARN[@]+"${HARNESS_WARN[@]}"}; do [ $i -gt 0 ] && printf ','; json_str "$w"; i=$((i + 1)); done
  printf ']}\n'
} >"$RUN/harness.json"

# ---- summary --------------------------------------------------------------------------------
PY="${PYTHON:-python3}"
if "$PY" -I "$ROOT/tools/diag_summary.py" "$RUN" >/dev/null; then
  echo >&2
  awk '/^## 0\. Verdict/ { p = 1 } /^## 1\. Run/ { p = 0 } p' "$RUN/DIAGNOSTIC_SUMMARY.md" >&2
  echo "live_diag: report -> $RUN/DIAGNOSTIC_SUMMARY.md" >&2
else
  echo "live_diag: diag_summary.py failed; raw logs are in $RUN" >&2
fi
exit "$RC"
