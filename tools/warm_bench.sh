#!/bin/bash
cd /Users/razvan-constantinbotezatu/nemo-engine || exit 1
W=$PWD/weights
SNAP=$HOME/.cache/nemo-engine/arena-warmstart.bin
rm -f "$SNAP"
summ() { jq -r --arg L "$1" '"\($L): misses \(.arena.misses) | hit \(.arena.hit_rate*100|floor)% | prefill \(.prefill_ms|round) ms | p50 \(.ms_per_step.p50) ms | decode \(.decode_tok_s) tok/s | warm ok=\(.arena.warm_ok // "?") entries=\(.arena.warm_entries // "?") | status \(.status)"'; }
tools/realrun_lock.sh ./build/nemo bench --weights-dir $W --backend metal --prompt-file tools/mtp_prompt_en.txt --prompt 64 --tokens 64 --log-level warn --kernel-events off 2>/dev/null | tail -1 | summ "cold"
ls -la "$SNAP" 2>/dev/null | awk '{print "snapshot:", $5, "bytes"}'
tools/realrun_lock.sh ./build/nemo bench --weights-dir $W --backend metal --prompt-file tools/mtp_prompt_en.txt --prompt 64 --tokens 64 --log-level warn --kernel-events off 2>/dev/null | tail -1 | summ "warm"
printf 'The capital of France is\n' | tools/realrun_lock.sh ./build/nemo chat --weights-dir $W --backend metal --log-level warn --max-tokens 24 --temp 0 2>/dev/null | grep -v '^{' | head -1 | cut -c1-120
