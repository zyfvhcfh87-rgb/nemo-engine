#!/usr/bin/env bash
# nemo serve tests (docs/design-gui-app.md P1):
#   1. opt: build/test_serve (-O2) unit tests + build/nemo -> tests/test_serve.py (HTTP integration)
#   2. san: the same with build/test_serve_san + build/nemo_san (ASan + UBSan)
#   3. fuzz: tests/run_fuzz.sh (P4: unit + black-box HTTP fuzz under ASan/UBSan, leak check;
#      NEMO_FUZZ_SECONDS, default 20; 0 skips)
# SYNTHETIC mini-models only: test_serve writes its own under build/serve/<tag>/model and
# build/diag_synth writes the one the server loads (build/serve/<tag>/cpu); nothing opens
# weights/** or ~/Downloads/**. Root Makefile untouched.
# Parent wiring at merge:  test-serve: ; tests/run_serve.sh
#
# usage: tests/run_serve.sh [opt|san|fuzz|all]     (default: all)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build"
MODE="${1:-all}"
PY="${PYTHON:-python3}"
export ASAN_OPTIONS="${ASAN_OPTIONS:-abort_on_error=1:detect_leaks=0}"
export UBSAN_OPTIONS="${UBSAN_OPTIONS:-print_stacktrace=1:halt_on_error=1}"

run() {   # tag test-binary-target nemo-target test-binary nemo-binary [py args]
  local tag="$1" tbt="$2" nt="$3" tb="$4" nb="$5"; shift 5
  local scratch="$BUILD/serve/$tag"
  echo "== build $tb + $nb"
  make -s -f "$ROOT/tests/serve.mk" "$tbt"
  make -s -f "$ROOT/tests/diag.mk" "$nt" diag-synth
  rm -rf "$scratch"
  mkdir -p "$scratch"
  "$BUILD/diag_synth" cpu "$scratch/cpu" >/dev/null
  echo "== run $tb"
  "$BUILD/$tb" "$scratch/unit"
  echo "== run test_serve.py ($tag)"
  "$PY" -I "$ROOT/tests/test_serve.py" --nemo "$BUILD/$nb" --model "$scratch/cpu" --scratch "$scratch" --tag "$tag" "$@"
}

case "$MODE" in
  opt) run opt test-serve-bin nemo test_serve nemo ;;
  san) run san test-serve-san-bin nemo-san test_serve_san nemo_san ;;
  fuzz) "$ROOT/tests/run_fuzz.sh" all ;;
  all) "$0" opt && "$0" san && "$0" fuzz ;;
  *) echo "usage: $0 [opt|san|fuzz|all]" >&2; exit 2 ;;
esac
