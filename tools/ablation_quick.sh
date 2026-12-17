#!/bin/bash
# Quick ablation: MTP on/off x arena size, real weights, direct bench (no harness overhead)
cd "$(dirname "$0")"
N=/Users/razvan-constantinbotezatu/nemo-engine/build/nemo
W=/Users/razvan-constantinbotezatu/nemo-engine/weights
run() {
  local label="$1"; shift
  echo "=== $label ==="
  "$N" bench --weights-dir "$W" --backend metal --prompt 64 --tokens 64 --log-level warn --kernel-events off "$@" 2>/dev/null | tail -1 | python3 -c "
import json,sys
d=json.loads(sys.stdin.read())
print('decode tok/s %.2f | p50 step %.1f ms | arena hit %.1f%% | misses %d | read %.1f GB | MTP acc %.3f (%.2f tok/step) | RSS %.1f GB' % (
  d['decode_tok_s'], d['ms_per_step']['p50'], d['arena']['hit_rate']*100, d['arena']['misses'],
  d['arena']['bytes_read']/1e9, d['mtp']['acceptance'], d['mtp']['tokens_per_step'], d['peak']['rss']/1e9))
"
}
run "baseline (mtp on, arena 16 GB)" --mtp on --arena-mb 16384
run "mtp off, arena 16 GB"           --mtp off --arena-mb 16384
run "mtp off, arena 24 GB"           --mtp off --arena-mb 24576
run "mtp on, arena 24 GB"            --mtp on --arena-mb 24576
echo "=== memory now ==="
memory_pressure 2>/dev/null | tail -1