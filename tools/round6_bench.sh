#!/bin/bash
cd /Users/razvan-constantinbotezatu/nemo-engine || exit 1
W=$PWD/weights; N=./build/nemo; SNAP="--arena-warm-file build/r6_snap.bin"
run() { local L="$1" pf="$2"; shift 2
  tools/realrun_lock.sh $N bench --weights-dir $W --backend metal --prompt-file "$pf" --prompt 512 --tokens 64 --log-level warn --kernel-events off $SNAP "$@" 2>/dev/null | tail -1 | jq -r --arg L "$L" '"\($L): \(.decode_tok_s) tok/s | p50 \(.ms_per_step.p50) ms | tok/step \(.mtp.tokens_per_step // 1) | acc \(.mtp.acceptance // 0) | wall \(.wall_ms) ms | \(.status)"'; }
warm() { tools/realrun_lock.sh $N bench --weights-dir $W --backend metal --prompt-file tools/mtp_prompt_en.txt --prompt 512 --tokens 8 --log-level warn --kernel-events off $SNAP 2>/dev/null | tail -1 | jq -r '"warmup: \(.arena.misses // "?") misses, wall \(.wall_ms) ms"'; }
warm
echo "== new defaults (prefetch_width 0 + demote on)"
run "en plain   " tools/mtp_prompt_en.txt
run "code plain " tools/spec_prompt_code.txt
run "code auto  " tools/spec_prompt_code.txt --spec auto
run "rep plain  " tools/spec_prompt_repeat.txt
run "rep auto   " tools/spec_prompt_repeat.txt --spec auto
echo "== short 64/64 warm"
tools/realrun_lock.sh $N bench --weights-dir $W --backend metal --prompt 64 --tokens 64 --log-level warn --kernel-events off $SNAP 2>/dev/null | tail -1 | jq -r '"64/64: \(.decode_tok_s) tok/s | p50 \(.ms_per_step.p50) ms | wall \(.wall_ms) ms"'
echo "== greedy identity chat temp 0 (plain vs auto)"
for m in "" "--spec auto"; do printf 'The capital of France is\n' | tools/realrun_lock.sh $N chat --weights-dir $W --backend metal --log-level warn --max-tokens 24 --temp 0 $m 2>/dev/null | grep -v '^{' | sha256sum | cut -c1-16; done