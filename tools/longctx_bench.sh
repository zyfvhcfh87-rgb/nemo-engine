#!/usr/bin/env bash
# longctx_bench.sh -- long-context benchmark + quality checks on REAL weights (issue #2).
# PARENT-RUN: one real-weight process at a time (every run goes through tools/realrun_lock.sh);
# ~25-30 min for the default set on the 64 GB Mac (prefill ~330 tok/s -> 128K prompt ~7 min).
#
# What it runs (each section can be switched off):
#   perf    bench at 4K / 8K / 32K / 128K prompt tokens (deterministic synthetic English text,
#           --prompt-file), --ctx = prompt + tokens + 64: prefill_ms / tok/s, decode tok/s and
#           p50, arena misses + bytes read, wall, peak RSS / footprint, planned memory (arena
#           budget + KV / indexer reserve from the init event)
#   check   the --dense-skip idx_k decision: per length, a teacher-forced logits comparison of
#           the default (--dense int8, idx_k int8) against --dense-skip router,idx_k (idx_k bf16);
#           a control length below the 2,048-key DSA top-k must be BITWISE identical (the indexer
#           selects every key there, so idx_k cannot matter); above it any drift is idx_k's
#   needle  greedy chat (temp 0) on a long prompt with a planted fact ("needle") at ~10% depth
#           and a question at the end: prints the reply, whether the fact was retrieved, and a
#           reply hash at two --chunk sizes (must match: the engine is chunk-invariant)
#   1m      (--smoke-1m) ctx 1,048,576, 8-token prompt, 8 tokens: allocation + planned memory
#
# Weights are never opened by this script: it only checks that the files exist and refuses
# to run otherwise. --dry-run prints the exact commands (no weights or binary needed).
#
# usage: tools/longctx_bench.sh [options] [-- extra nemo args]
#   --weights-dir DIR     (default <repo>/weights, else ~/nemo-engine/weights)
#   --nemo PATH           (default <repo>/build/nemo)        --backend metal|cpu (default metal)
#   --out DIR             (default <repo>/build/longctx_bench) --snap FILE (default <repo>/build/lc_snap.bin)
#   --lengths "L..."      perf prompt lengths (default "4096 8192 32768 131072")
#   --tokens N            perf decode tokens (default 64)    --chunk N (prefill chunk; engine default 64)
#   --check-lengths "L.." (default "4096 8192 32768")        --check-tokens N (default 64)
#   --control-len N       (default 1024)  --topk N (DSA top-k, default 2048; the control needs len+tokens+1 <= topk)
#   --needle-lengths "L.." (approx. prompt tokens, default "8192 32768")  --needle-tokens N (default 24)
#   --no-perf --no-check --no-needle --no-warmup --smoke-1m --keep-dumps
#   --no-lock             skip tools/realrun_lock.sh (SYNTHETIC weights only)
#   --dry-run             print the commands, run nothing
set -o pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NEMO="$ROOT/build/nemo"; W=""; BACKEND=metal; OUT="$ROOT/build/longctx_bench"; SNAP="$ROOT/build/lc_snap.bin"
LENGTHS="4096 8192 32768 131072"; TOKENS=64; CHUNK=""
CHECK_LENGTHS="4096 8192 32768"; CHECK_TOKENS=64; CONTROL_LEN=1024; TOPK=2048
NEEDLE_LENGTHS="8192 32768"; NEEDLE_TOKENS=96
DO_PERF=1; DO_CHECK=1; DO_NEEDLE=1; DO_1M=0; WARMUP=1; LOCK=1; DRY=0; KEEP=0
SEED=20261218
EXTRA=()
die() { echo "longctx_bench: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --weights-dir) W="$2"; shift ;;
    --nemo) NEMO="$2"; shift ;;
    --backend) BACKEND="$2"; shift ;;
    --out) OUT="$2"; shift ;;
    --snap) SNAP="$2"; shift ;;
    --lengths) LENGTHS="$2"; shift ;;
    --tokens) TOKENS="$2"; shift ;;
    --chunk) CHUNK="$2"; shift ;;
    --check-lengths) CHECK_LENGTHS="$2"; shift ;;
    --check-tokens) CHECK_TOKENS="$2"; shift ;;
    --control-len) CONTROL_LEN="$2"; shift ;;
    --topk) TOPK="$2"; shift ;;
    --needle-lengths) NEEDLE_LENGTHS="$2"; shift ;;
    --needle-tokens) NEEDLE_TOKENS="$2"; shift ;;
    --no-perf) DO_PERF=0 ;;
    --no-check) DO_CHECK=0 ;;
    --no-needle) DO_NEEDLE=0 ;;
    --no-warmup) WARMUP=0 ;;
    --smoke-1m) DO_1M=1 ;;
    --keep-dumps) KEEP=1 ;;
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
command -v jq >/dev/null || die "needs jq"

# ---- refuse without weights (existence only: nothing under the weights dir is read here) ----
MISSING=""
for f in dense.bin experts.bin manifest.json params.json tekken.json; do [ -f "$W/$f" ] || MISSING="$MISSING $f"; done
if [ -n "$MISSING" ]; then
  if [ "$DRY" = 1 ]; then echo "# note: weights dir $W is missing:$MISSING (dry run: commands only)"
  else die "refusing to run: weights dir '$W' is missing:$MISSING (pass --weights-dir, or --dry-run)"; fi
fi
[ "$DRY" = 1 ] || [ -x "$NEMO" ] || die "no nemo binary at $NEMO (make, or --nemo PATH)"
mkdir -p "$OUT" "$(dirname "$SNAP")"
OUT="$(cd "$OUT" && pwd)"

LOCKCMD=(); [ "$LOCK" = 1 ] && LOCKCMD=("$ROOT/tools/realrun_lock.sh")
COMMON=(--weights-dir "$W" --backend "$BACKEND" --kernel-events off --arena-warm-file "$SNAP")
[ -n "$CHUNK" ] && COMMON+=(--chunk "$CHUNK")
[ ${#EXTRA[@]} -gt 0 ] && COMMON+=("${EXTRA[@]}")

# run OUTSTEM cmd...: stdout -> OUTSTEM.out, stderr -> OUTSTEM.err; the command is echoed
run() {
  local stem="$1"; shift
  echo "+ $(printf '%q ' ${LOCKCMD[@]+"${LOCKCMD[@]}"} "$@")> $(printf '%q' "$stem.out") 2> $(printf '%q' "$stem.err")"
  [ "$DRY" = 1 ] && return 0
  ${LOCKCMD[@]+"${LOCKCMD[@]}"} "$@" > "$stem.out" 2> "$stem.err" < /dev/null
  local rc=$?
  [ $rc -eq 0 ] || echo "  ! exit $rc (see $stem.err)"
  return $rc
}

# ---- deterministic synthetic English (MINSTD LCG, exact in awk doubles: same text everywhere) ----
# gen_text FILE WORDS SEED [NEEDLE_AT_WORD NEEDLE QUESTION]
gen_text() {
  awk -v words="$2" -v seed="$3" -v nat="${4:-0}" -v needle="${5:-}" -v question="${6:-}" '
  function r(n) { x = (x * 48271) % 2147483647; return int(x / 2147483647 * n) }
  function cap(s) { return toupper(substr(s, 1, 1)) substr(s, 2) }
  BEGIN {
    x = seed % 2147483646 + 1
    nS = split("the committee|a quiet river|the old engineer|our neighbour|the northern archive|a small bakery|the city council|every student|the night train|a careful reader|the research team|the harbour master|a travelling musician|the village school|the new library|an elderly farmer|the museum guide|a young doctor|the mountain road|the weather station", S, "|")
    nV = split("described|repaired|visited|measured|ignored|painted|recorded|explained|carried|rebuilt|discovered|questioned|organised|followed|protected|replaced|studied|announced|delivered|remembered", V, "|")
    nO = split("the wooden bridge|a long letter|the broken clock|three green boxes|the annual report|a forgotten garden|the stone tower|the evening market|a narrow street|the copper kettle|an unusual map|the winter harvest|a blue umbrella|the river crossing|seven old photographs|the station clock|a heavy suitcase|the empty theatre|the lighthouse lamp|a paper lantern", O, "|")
    nA = split("before sunrise|with great care|in the spring of 1987|after a long delay|without any help|for nearly forty days|during the storm|on a Tuesday morning|at the end of the summer|for the second time|in complete silence|despite the rain|near the old mill|by the light of a lamp|after the meeting|in less than an hour|with some reluctance|on the far side of town|before the holidays|while everyone watched", A, "|")
    nC = split("Later,|Meanwhile,|As a result,|In the end,|Some time afterwards,|Even so,|At first,|Soon after,", C, "|")
    w = 0; para = 0; sec = 1; planted = (needle == "")
    printf "Section 1.\n\n"
    while (w < words) {
      ns = 4 + r(5); line = ""
      for (i = 0; i < ns; i++) {
        s = S[1 + r(nS)] " " V[1 + r(nV)] " " O[1 + r(nO)] " " A[1 + r(nA)] "."
        s = (r(4) == 0) ? C[1 + r(nC)] " " s : cap(s)
        line = line (i ? " " : "") s
        w += split(s, tmp, " ")
      }
      print line; print ""
      para++
      if (!planted && w >= nat) { print needle; print ""; planted = 1 }
      if (para % 12 == 0) { sec++; printf "Section %d.\n\n", sec }
    }
    if (question != "") print question
  }' > "$1"
}

maxlen=0
for L in $LENGTHS $CHECK_LENGTHS $CONTROL_LEN; do [ "$L" -gt "$maxlen" ] && maxlen=$L; done
PF="$OUT/prompt_text.txt"   # >= 1 token per word, so maxlen words cover every --prompt cut
gen_text "$PF" "$maxlen" "$SEED"
NEEDLE_CODE=4729
NEEDLE_TEXT="Important: the access code for the blue vault is $NEEDLE_CODE. Remember this code."
NEEDLE_Q="Question: according to the text above, what is the access code for the blue vault? Answer with the number only."
echo "# longctx_bench: weights $W | backend $BACKEND | nemo $NEMO | out $OUT | snapshot $SNAP"
echo "# prompt text $PF ($(wc -w < "$PF" | tr -d ' ') words, seed $SEED)"
RESULTS="$OUT/results.md"
[ "$DRY" = 1 ] || : > "$RESULTS"
say() { echo "$*"; [ "$DRY" = 1 ] || echo "$*" >> "$RESULTS"; }
gb() { awk -v b="${1:-0}" 'BEGIN { printf "%.2f", b / 1e9 }'; }

if [ "$WARMUP" = 1 ]; then
  echo "== warm-up (clock ramp + arena snapshot write)"
  run "$OUT/warmup" "$NEMO" bench "${COMMON[@]}" --log-level warn --prompt-file "$PF" --prompt 64 --tokens 8
fi

# ---------------------------------------------------------------------------------- perf
if [ "$DO_PERF" = 1 ]; then
  echo "== perf: $LENGTHS prompt tokens, $TOKENS decode tokens"
  for L in $LENGTHS; do
    ctx=$((L + TOKENS + 64))
    run "$OUT/perf_$L" "$NEMO" bench "${COMMON[@]}" --log-level info --log-file "$OUT/perf_$L.jsonl" \
      --summary-file "$OUT/perf_$L.json" --ctx "$ctx" --prompt-file "$PF" --prompt "$L" --tokens "$TOKENS"
  done
  if [ "$DRY" = 0 ]; then
    say ""
    say "### perf ($BACKEND, $TOKENS decode tokens)"
    say ""
    say "| prompt | status | prefill ms | prefill tok/s | decode tok/s | step p50 ms | arena misses | arena GB read | wall s | KV+indexer reserved GB | arena planned GB | peak RSS GB | peak footprint GB |"
    say "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    for L in $LENGTHS; do
      S="$OUT/perf_$L.json"; [ -s "$S" ] || { say "| $L | no summary | | | | | | | | | | | |"; continue; }
      KVB=$(jq -r 'select(.ev=="init") | (.kv.kv_reserved_bytes + .kv.indexer_reserved_bytes)' "$OUT/perf_$L.jsonl" 2>/dev/null | head -1)
      row=$(jq -r '[.prompt_tokens, .status, (.prefill_ms|floor), (.prefill_tok_s*10|round/10), (.decode_tok_s*100|round/100),
                    (.ms_per_step.p50*10|round/10), .arena.misses, (.arena.bytes_read/1e7|round/100), (.wall_ms/100|round/10),
                    ((.arena_budget.planned_bytes // 0)/1e7|round/100), (.peak.rss/1e7|round/100), (.peak.footprint/1e7|round/100)] | @tsv' "$S")
      set -- $row
      say "| $1 | $2 | $3 | $4 | $5 | $6 | $7 | $8 | $9 | $(gb "$KVB") | ${10} | ${11} | ${12} |"
      [ "$1" = "$L" ] || say "  (warning: prompt_tokens $1 != requested $L -- the text was too short)"
    done
  fi
fi

# ---------------------------------------------------------------------------------- idx_k check
if [ "$DO_CHECK" = 1 ]; then
  echo "== idx_k check: control $CONTROL_LEN, lengths $CHECK_LENGTHS; $CHECK_TOKENS teacher-forced readouts"
  [ $((CONTROL_LEN + CHECK_TOKENS + 1)) -le "$TOPK" ] || echo "  ! control $CONTROL_LEN + $CHECK_TOKENS tokens exceeds the top-k $TOPK: not a control"
  for L in $CONTROL_LEN $CHECK_LENGTHS; do
    ctx=$((L + CHECK_TOKENS + 64))
    run "$OUT/idxk_ref_$L" "$NEMO" bench "${COMMON[@]}" --log-level warn --summary-file "$OUT/idxk_ref_$L.json" \
      --ctx "$ctx" --prompt-file "$PF" --prompt "$L" --tokens "$CHECK_TOKENS" --dense-skip router,idx_k --logits-dump "$OUT/lg_$L.bin"
    run "$OUT/idxk_test_$L" "$NEMO" bench "${COMMON[@]}" --log-level warn --summary-file "$OUT/idxk_test_$L.json" \
      --ctx "$ctx" --prompt-file "$PF" --prompt "$L" --tokens "$CHECK_TOKENS" --logits-ref "$OUT/lg_$L.bin"
    [ "$DRY" = 1 ] || [ "$KEEP" = 1 ] || rm -f "$OUT/lg_$L.bin"
  done
  if [ "$DRY" = 0 ]; then
    say ""
    say "### idx_k: default (int8) vs --dense-skip router,idx_k (bf16), teacher-forced logits"
    say ""
    say "| prompt | readouts | argmax agree | rel-L2 mean | rel-L2 max | TV mean | TV max | verdict |"
    say "|---|---|---|---|---|---|---|---|"
    VERDICT="keep idx_k int8"; NBAD=0; NOK=0
    for L in $CONTROL_LEN $CHECK_LENGTHS; do
      S="$OUT/idxk_test_$L.json"
      if ! jq -e '.logits_ref_check' "$S" >/dev/null 2>&1; then say "| $L | no logits_ref_check | | | | | | run failed |"; NBAD=$((NBAD + 1)); continue; fi
      row=$(jq -r '.logits_ref_check | [.readouts, .argmax_agree, .rel_l2_mean, .rel_l2_max, .tv_mean, .tv_max] | @tsv' "$S")
      set -- $row
      if [ $((L + CHECK_TOKENS + 1)) -le "$TOPK" ]; then
        v=$(awk -v m="$4" -v n="$1" -v a="$2" 'BEGIN { print (m == 0 && n == a) ? "control: bitwise identical (ok)" : "CONTROL FAILED: harness compares more than idx_k" }')
        case "$v" in CONTROL*) NBAD=$((NBAD + 1)); VERDICT="inconclusive (control failed)";; esac
      else
        # rule: at most 1 argmax flip per 64 readouts and TV mean <= 3e-3 (the router precedent:
        # quantizing the discrete MoE top-k added +3.2e-3 TV and was kept bf16, REPORT-dense-quant §3)
        v=$(awk -v n="$1" -v a="$2" -v tv="$5" 'BEGIN { lim = int(n / 64); if (lim < 1) lim = 1
              print ((n - a) <= lim && tv <= 3e-3) ? "int8 ok" : "skip idx_k" }')
        [ "$v" = "int8 ok" ] && NOK=$((NOK + 1))
        [ "$v" = "skip idx_k" ] && [ "$NBAD" -eq 0 ] && VERDICT="default --dense-skip router,idx_k for ctx > $TOPK (or always: identical below)"
      fi
      say "| $L | $1 | $2 | $3 | $4 | $5 | $6 | $v |"
    done
    say ""
    say "decision: $VERDICT"
  fi
fi

# ---------------------------------------------------------------------------------- needle
if [ "$DO_NEEDLE" = 1 ]; then
  echo "== needle: greedy chat, approx. $NEEDLE_LENGTHS prompt tokens, $NEEDLE_TOKENS tokens, chunk 64 vs 48"
  [ "$DRY" = 1 ] || { say ""; say "### needle retrieval (greedy chat, temp 0)"; say ""
                      say "| approx. tokens | prompt tokens | chunk 64 hash | chunk 48 hash | chunk-invariant | needle $NEEDLE_CODE retrieved | reply (chunk 64) |"
                      say "|---|---|---|---|---|---|---|"; }
  for L in $NEEDLE_LENGTHS; do
    NF="$OUT/needle_$L.txt"
    words=$((L * 7 / 10)); gen_text "$NF" "$words" $((SEED + L)) $((words / 10)) "$NEEDLE_TEXT" "$NEEDLE_Q"
    ctx=$((L * 2 + 1024))
    for c in 64 48; do
      run "$OUT/needle_${L}_c$c" "$NEMO" chat "${COMMON[@]}" --log-level warn --summary-file "$OUT/needle_${L}_c$c.json" \
        --ctx "$ctx" --chunk "$c" --spec off --temp 0 --max-tokens "$NEEDLE_TOKENS" --prompt-file "$NF"
    done
    if [ "$DRY" = 0 ]; then
      h() { grep -v '^{' "$1" | shasum -a 256 | cut -c1-16; }
      h64=$(h "$OUT/needle_${L}_c64.out"); h48=$(h "$OUT/needle_${L}_c48.out")
      pt=$(jq -r '.prompt_tokens' "$OUT/needle_${L}_c64.json" 2>/dev/null)
      reply=$(grep -v '^{' "$OUT/needle_${L}_c64.out" | tr '\n|' '  ' | sed 's/  */ /g' | cut -c1-120)
      found=no; grep -v '^{' "$OUT/needle_${L}_c64.out" | grep -q "$NEEDLE_CODE" && found=yes
      same=no; [ "$h64" = "$h48" ] && same=yes
      say "| $L | $pt | $h64 | $h48 | $same | $found | $reply |"
    fi
  done
fi

# ---------------------------------------------------------------------------------- 1M smoke
if [ "$DO_1M" = 1 ]; then
  echo "== smoke: ctx 1048576, 8-token prompt, 8 tokens"
  run "$OUT/smoke_1m" "$NEMO" bench "${COMMON[@]}" --log-level info --log-file "$OUT/smoke_1m.jsonl" \
    --summary-file "$OUT/smoke_1m.json" --ctx 1048576 --prompt-file "$PF" --prompt 8 --tokens 8
  if [ "$DRY" = 0 ]; then
    S="$OUT/smoke_1m.json"
    KVB=$(jq -r 'select(.ev=="init") | (.kv.kv_reserved_bytes + .kv.indexer_reserved_bytes)' "$OUT/smoke_1m.jsonl" 2>/dev/null | head -1)
    row=$(jq -r '[.status, (.decode_tok_s*100|round/100), ((.arena_budget.planned_bytes // 0)/1e7|round/100), (.peak.rss/1e7|round/100), (.peak.footprint/1e7|round/100), .warnings] | @tsv' "$S" 2>/dev/null)
    set -- $row
    say ""
    say "### 1M smoke: status ${1:-none} | decode tok/s ${2:-} | KV+indexer reserved $(gb "$KVB") GB | arena planned ${3:-} GB | peak RSS ${4:-} GB | footprint ${5:-} GB | warnings ${6:-}"
  fi
fi
[ "$DRY" = 1 ] || echo "# results: $RESULTS"
