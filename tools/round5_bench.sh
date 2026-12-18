#!/bin/bash
cd /Users/razvan-constantinbotezatu/nemo-engine || exit 1
W=$PWD/weights; N=./build/nemo
run() { local L="$1" pf="$2"; shift 2
  tools/realrun_lock.sh $N bench --weights-dir $W --backend metal --prompt-file "$pf" --prompt 64 --tokens 64 --log-level warn --kernel-events off "$@" 2>/dev/null | tail -1 | jq -r --arg L "$L" '"\($L): decode \(.decode_tok_s) tok/s | p50 \(.ms_per_step.p50) ms | tok/step \(.mtp.tokens_per_step // 1) | acc \(.mtp.acceptance // 0) | \(.status)"'; }
echo "== en: plain vs auto"; run "en plain" tools/mtp_prompt_en.txt; run "en auto " tools/mtp_prompt_en.txt --spec auto
echo "== code: auto"; run "code auto" tools/spec_prompt_code.txt --spec auto
echo "== rep: auto"; run "rep auto " tools/spec_prompt_repeat.txt --spec auto
echo "== greedy identity (chat temp 0)"; for m in "" "--spec auto"; do printf 'The capital of France is\n' | tools/realrun_lock.sh $N chat --weights-dir $W --backend metal --log-level warn --max-tokens 24 --temp 0 $m 2>/dev/null | grep -v '^{' | sha256sum | cut -c1-16; done