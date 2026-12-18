#!/bin/bash
# expgap_ab.sh -- interleaved locked A/B of decode step time (experts-gap round).
# Usage: tools/expgap_ab.sh ROUNDS "label|binary|extra args" "label|binary|extra args" ...
# Each round runs every variant once back-to-back under ONE realrun lock hold (adjacent in
# time), rotating the order per round. Prints one JSON-ish line per run + medians per label.
cd "$(dirname "$0")/.." || exit 1
W=/Users/razvan-constantinbotezatu/nemo-engine/weights
ROUNDS=${1:-3}; shift
PROMPT=${PROMPT:-tools/mtp_prompt_en.txt}
OUT=${OUT:-build/ab_runs.tsv}
: > "$OUT.tmp"
for r in $(seq 1 "$ROUNDS"); do
  n=$#; vars=("$@")
  # rotate start index per round
  order=(); for i in $(seq 0 $((n - 1))); do order+=( $(( (i + r - 1) % n )) ); done
  script="set -e"
  for i in "${order[@]}"; do
    IFS='|' read -r lab bin extra <<< "${vars[$i]}"
    script="$script; printf '%s\t' '$lab'; $bin bench --weights-dir $W --backend metal --prompt-file $PROMPT --prompt 512 --tokens 64 --log-level warn --kernel-events off --arena-warm-file build/ab_snap.bin $extra 2>/dev/null | tail -1 | jq -r '[.ms_per_step.p50, .decode_tok_s, .arena.misses] | @tsv'"
  done
  tools/realrun_lock.sh bash -c "$script" | tee -a "$OUT.tmp"
done
mv "$OUT.tmp" "$OUT"
python3 - "$OUT" <<'EOF'
import sys, statistics as st
from collections import defaultdict
d = defaultdict(list)
for line in open(sys.argv[1]):
    f = line.split()
    if len(f) >= 3:
        d[f[0]].append((float(f[1]), float(f[2])))
for k, v in d.items():
    print(f"{k:12s} n={len(v)} p50 median {st.median([a for a, _ in v]):.3f} ms  tok/s median {st.median([b for _, b in v]):.2f}   p50s {[a for a, _ in v]}")
EOF
