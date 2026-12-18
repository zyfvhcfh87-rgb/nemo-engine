#!/usr/bin/env bash
# nemo eval tests (GitHub issue #1: teacher-forced perplexity + multiple-choice scoring):
#   1. opt: build/test_eval_unit (-O2) pure-helper unit tests + build/nemo -> tests/test_eval.py
#      (CLI integration on the synthetic CPU model, CPU vs Metal on the metal-shaped one, SIGINT)
#   2. san: build/test_eval_unit_san + build/nemo_san (ASan + UBSan) -> the same minus Metal /
#      SIGINT (--quick)
# SYNTHETIC mini-models only: build/diag_synth writes them under build/eval/ (CPU ~5 MB,
# metal-shaped ~18 MB); build/tok_cli (root Makefile target, unchanged) is the token-count
# oracle. Nothing opens weights/** or ~/Downloads/**. Root Makefile untouched.
# Parent wiring at merge:  test-eval: ; tests/run_eval.sh
#
# usage: tests/run_eval.sh [opt|san|all]     (default: all)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build"
SCRATCH="$BUILD/eval"
MODE="${1:-all}"
PY="${PYTHON:-python3}"
export ASAN_OPTIONS="${ASAN_OPTIONS:-abort_on_error=1:detect_leaks=0}"
export UBSAN_OPTIONS="${UBSAN_OPTIONS:-print_stacktrace=1:halt_on_error=1}"

synth() {
  make -s -f "$ROOT/tests/diag.mk" diag-synth
  make -s -C "$ROOT" build/tok_cli
  mkdir -p "$SCRATCH"
  rm -rf "$SCRATCH"/opt_* "$SCRATCH"/san_* "$SCRATCH/cpu" "$SCRATCH/metal"
  "$BUILD/diag_synth" cpu "$SCRATCH/cpu" >/dev/null
  "$BUILD/diag_synth" metal "$SCRATCH/metal" >/dev/null
}

run() {   # tag unit-target nemo-target unit-binary nemo-binary [py args]
  local tag="$1" ut="$2" nt="$3" ub="$4" nb="$5"; shift 5
  echo "== build $ub + $nb"
  make -s -f "$ROOT/tests/eval.mk" "$ut"
  make -s -f "$ROOT/tests/diag.mk" "$nt"
  synth
  echo "== run $ub"
  "$BUILD/$ub"
  echo "== run test_eval.py ($tag)"
  "$PY" -I "$ROOT/tests/test_eval.py" --nemo "$BUILD/$nb" --tok-cli "$BUILD/tok_cli" --scratch "$SCRATCH" --tag "$tag" "$@"
}

case "$MODE" in
  opt) run opt test-eval-unit-bin nemo test_eval_unit nemo ;;
  san) run san test-eval-unit-san-bin nemo-san test_eval_unit_san nemo_san --quick ;;
  all) "$0" opt && "$0" san ;;
  *) echo "usage: $0 [opt|san|all]" >&2; exit 2 ;;
esac
