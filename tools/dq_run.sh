#!/bin/bash
# dq_run.sh -- real-weight runs of the dense-quant round (REPORT-dense-quant.md), always
# through tools/realrun_lock.sh. Output goes to build/runs/<tag>.txt.
#   tools/dq_run.sh base|new <tag> bench64|bench512|chat48|chat96g [extra nemo args...]
# base = build/nemo_base with the pre-change kernels (build/base_src, `git archive` of the
# base commit); new = build/nemo with this tree's kernels.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
W=/Users/razvan-constantinbotezatu/nemo-engine/weights
which="$1"; tag="$2"; what="$3"; shift 3
case "$which" in
  base) BIN=(./build/nemo_base); KD=(--kernels-dir build/base_src) ;;
  new) BIN=(./build/${NEMO_NEW:-nemo_final_v2}); KD=(--kernel-events off) ;;
  *) echo "base|new" >&2; exit 2 ;;
esac
mkdir -p build/runs
OUT="build/runs/$tag.txt"
Q='In two sentences, why is the sky blue?'
case "$what" in
  bench64)  tools/dq_lock.sh "${BIN[@]}" bench --weights-dir "$W" --backend metal --prompt 64 --tokens 64 --log-level warn --kernel-events off "${KD[@]}" "$@" > "$OUT" 2>&1 ;;
  bench512) tools/dq_lock.sh "${BIN[@]}" bench --weights-dir "$W" --backend metal --prompt 512 --tokens 64 --log-level warn --kernel-events off "${KD[@]}" "$@" > "$OUT" 2>&1 ;;
  chat48)   printf '%s\n/quit\n' "$Q" | tools/dq_lock.sh "${BIN[@]}" chat --weights-dir "$W" --backend metal --log-level warn --mtp off --max-tokens 48 "${KD[@]}" "$@" > "$OUT" 2>&1 ;;
  chat96g)  printf '%s\n/quit\n' "$Q" | tools/dq_lock.sh "${BIN[@]}" chat --weights-dir "$W" --backend metal --log-level warn --mtp off --temp 0 --max-tokens 96 "${KD[@]}" "$@" > "$OUT" 2>&1 ;;
  raw)      tools/dq_lock.sh "${BIN[@]}" "$@" --weights-dir "$W" "${KD[@]}" > "$OUT" 2>&1 ;;
  *) echo "unknown run $what" >&2; exit 2 ;;
esac
rc=$?
echo "== $tag ($which $what $*) rc=$rc"
grep -h '^bench:\|^\[stats\]\|^\[dense' "$OUT" | grep -v 'layer time' || true
case "$what" in chat*) grep -v '^{' "$OUT" | grep -v '^\[' | head -20 ;; esac
exit $rc
