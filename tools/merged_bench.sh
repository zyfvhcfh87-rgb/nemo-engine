#!/bin/bash
# Combined real-weight measurement after all 4 levers merged (f36c36b..725b9c7).
cd /Users/razvan-constantinbotezatu/nemo-engine || exit 1
W=$PWD/weights
N=./build/nemo
echo "=== bench 64/64 (decode, compare to 23.3 baseline at arena 24 GB, mtp off) ==="
tools/realrun_lock.sh $N bench --weights-dir $W --backend metal --prompt 64 --tokens 64 --log-level warn --kernel-events off 2>/dev/null | tail -1 | jq -r '"decode \(.decode_tok_s) tok/s | p50 step \(.ms_per_step.p50) ms | arena hit \(.arena.hit_rate*100|floor)% | misses \(.arena.misses) | evictions \(.arena.evictions) | RSS \(.peak.rss/1e9*10|floor/10) GB | status \(.status)"'
echo "=== bench 512/64 (prefill, compare to 16.2 s / 31.5 tok/s baseline) ==="
tools/realrun_lock.sh $N bench --weights-dir $W --backend metal --prompt 512 --tokens 64 --log-level warn --kernel-events off 2>/dev/null | tail -1 | jq -r '"prefill \(.prefill_ms/1000) s (\(.prefill_tok_s) tok/s) | decode \(.decode_tok_s) tok/s | RSS \(.peak.rss/1e9*10|floor/10) GB | status \(.status)"'
echo "=== chat sanity (English, defaults) ==="
printf 'Say hello in one short sentence.\n/quit\n' | tools/realrun_lock.sh $N chat --weights-dir $W --backend metal --log-level warn --max-tokens 40 2>&1 | grep -v '^{' | tail -3 | cut -c1-200