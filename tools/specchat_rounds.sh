#!/bin/bash
# specchat_rounds.sh -- interleaved A/B rounds over classes x seeds x configs (tools/specchat_ab.sh).
# Usage: OUT=file ROUNDS=3 SEEDS="1 2 3" TEMP=0.7 CLASSES="prose code rep mixed" \
#        tools/specchat_rounds.sh "label|binary|flags" ["label|binary|flags" ...]
# Every (class, seed) cell runs all configs back to back; the config order rotates per round and
# per seed so no config always runs first. Appends TSV lines (tools/specchat_ab.sh format) to $OUT.
set -u
cd "$(dirname "$0")/.." || exit 1
OUT=${OUT:-/tmp/specchat.tsv}
ROUNDS=${ROUNDS:-3}
SEEDS=${SEEDS:-"1 2 3"}
TEMP=${TEMP:-0.7}
CLASSES=${CLASSES:-"prose code rep mixed"}
CFGS=("$@")
n=${#CFGS[@]}
for r in $(seq 1 "$ROUNDS"); do
  for c in $CLASSES; do
    si=0
    for s in $SEEDS; do
      si=$((si + 1))
      for k in $(seq 0 $((n - 1))); do
        i=$(( (k + r - 1 + si - 1) % n ))
        IFS='|' read -r L B F <<< "${CFGS[$i]}"
        # shellcheck disable=SC2086
        line=$(tools/specchat_ab.sh "$B" "$L" "$c" "$TEMP" "$s" $F)
        printf '%s\t%s\n' "$r" "$line" | tee -a "$OUT"
      done
    done
  done
done
