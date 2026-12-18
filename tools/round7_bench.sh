#!/bin/bash
# Round-7 verification bench. Warmed (first run after idle reads cold), worktree-local snapshot.
cd /Users/razvan-constantinbotezatu/nemo-engine || exit 1
W=$PWD/weights; N=./build/nemo; SNAP="--arena-warm-file build/r7_snap.bin"
bench() { tools/realrun_lock.sh $N bench --weights-dir $W --backend metal --log-level warn --kernel-events off $SNAP "$@" 2>/dev/null | tail -1; }
run() { local L="$1"; shift; bench "$@" | jq -r --arg L "$L" '"\($L): tok/s \(.decode_tok_s) | p50 \(.ms_per_step.p50) ms | prefill \(.prefill_ms) ms | wall \(.wall_ms) ms"'; }
# warm-up (clock ramp + snapshot write)
run "warmup     " --prompt-file tools/mtp_prompt_en.txt --prompt 512 --tokens 8 >/dev/null
run "warmup-64  " --prompt 64 --tokens 8 >/dev/null
echo "== decode 64/64 warm (x3)"
for i in 1 2 3; do run "64/64 #$i   " --prompt 64 --tokens 64; done
echo "== prefill 512 (x2)"
for i in 1 2; do run "code-512 #$i" --prompt-file tools/spec_prompt_code.txt --prompt 512 --tokens 8; done
echo "== greedy chat hash (temp 0)"
for m in "" "--spec auto"; do
  printf 'The capital of France is\n' | tools/realrun_lock.sh $N chat --weights-dir $W --backend metal --log-level warn --max-tokens 24 --temp 0 $SNAP $m 2>/dev/null | grep -v '^{' | sha256sum | cut -c1-16 | sed "s/^/  ${m:-plain}: /"
done
