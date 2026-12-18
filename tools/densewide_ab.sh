#!/bin/bash
# densewide_ab.sh -- real-weight checks for the dense-wide round (REPORT-densewide.md).
# Base binary: build/base_src/build/nemo (git archive of the base commit, built with its own
# kernels); new: build/nemo. Worktree-local arena snapshot build/ab_snap.bin. Every nemo run
# goes through tools/realrun_lock.sh (one real-weight process on the box at a time).
#
#   tools/densewide_ab.sh logits          # greedy logits dumps base vs new (cmp: bitwise?)
#   tools/densewide_ab.sh chat            # greedy chat replies, plain and --spec auto, base vs new
#   tools/densewide_ab.sh kev TAG         # kernel-events profile of TAG (base|new) -> build/runs/kev_TAG.jsonl
#   tools/densewide_ab.sh ab N            # N interleaved base/new bench pairs (p50, tok/s)
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT" || exit 1
W=/Users/razvan-constantinbotezatu/nemo-engine/weights
SNAP=build/ab_snap.bin
R=build/runs; mkdir -p "$R"
bin() { [ "$1" = base ] && echo build/base_src/build/nemo || echo build/nemo; }
BENCH=(bench --weights-dir "$W" --backend metal --prompt-file tools/mtp_prompt_en.txt --prompt 512 --tokens 64
       --log-level warn --kernel-events off --arena-warm-file "$SNAP")
last_json() { tail -1 "$1" | python3 -c 'import json,sys
d=json.loads(sys.stdin.read()); print("p50 %.3f tok/s %.2f wall %.0f misses %s" % (d["ms_per_step"]["p50"], d["decode_tok_s"], d["wall_ms"], d["arena"]["misses"]))'; }

case "${1:-}" in
logits)
  for t in base new; do
    tools/realrun_lock.sh "$(bin $t)" bench --weights-dir "$W" --backend metal --prompt-file tools/mtp_prompt_en.txt \
      --prompt 512 --tokens 32 --temp 0 --mtp off --log-level warn --kernel-events off --arena-warm-file "$SNAP" \
      --logits-dump "$R/lg_$t.lg" > "$R/lg_$t.txt" 2>&1
    echo "$t rc=$? $(last_json "$R/lg_$t.txt")"
  done
  ls -l "$R/lg_base.lg" "$R/lg_new.lg"
  if cmp -s "$R/lg_base.lg" "$R/lg_new.lg"; then echo "logits: BITWISE identical"; else echo "logits: DIFFER"; cmp "$R/lg_base.lg" "$R/lg_new.lg" | head -2; fi
  ;;
chat)
  Q='In two sentences, why is the sky blue?'
  for mode in plain auto; do
    for t in base new; do
      extra=(); [ "$mode" = auto ] && extra=(--spec auto)
      printf '%s\n/quit\n' "$Q" | tools/realrun_lock.sh "$(bin $t)" chat --weights-dir "$W" --backend metal --temp 0 \
        --max-tokens 96 --log-level warn --kernel-events off --arena-warm-file "$SNAP" ${extra[@]+"${extra[@]}"} > "$R/chat_${mode}_$t.txt" 2> "$R/chat_${mode}_$t.err"
      echo "$mode $t rc=$? $(wc -c < "$R/chat_${mode}_$t.txt") bytes"
    done
    # reply text = every line but the trailing stats JSON (timings differ run to run)
    if cmp -s <(sed '$d' "$R/chat_${mode}_base.txt") <(sed '$d' "$R/chat_${mode}_new.txt"); then
      echo "chat $mode: reply text IDENTICAL ($(sed '$d' "$R/chat_${mode}_new.txt" | wc -c | tr -d ' ') bytes)"
    else echo "chat $mode: reply text DIFFER"; fi
  done
  ;;
kev)
  t="${2:-new}"
  tools/realrun_lock.sh "$(bin $t)" "${BENCH[@]}" > /dev/null 2>&1   # warm
  tools/realrun_lock.sh "$(bin $t)" bench --weights-dir "$W" --backend metal --prompt-file tools/mtp_prompt_en.txt \
    --prompt 512 --tokens 64 --log-level debug --kernel-events on --arena-warm-file "$SNAP" \
    --log-file "$R/kev_$t.jsonl" > "$R/kev_$t.txt" 2>&1
  echo "kev $t rc=$? $(last_json "$R/kev_$t.txt")"
  python3 tools/densewide_kev.py "$R/kev_$t.jsonl"
  ;;
ab)
  n="${2:-3}"
  for i in $(seq 1 "$n"); do
    for t in base new; do
      tools/realrun_lock.sh "$(bin $t)" "${BENCH[@]}" > "$R/ab_${t}_$i.txt" 2>&1
      echo "pair $i $t rc=$? $(last_json "$R/ab_${t}_$i.txt")"
    done
  done
  ;;
*) sed -n 2,12p "$0"; exit 2 ;;
esac
