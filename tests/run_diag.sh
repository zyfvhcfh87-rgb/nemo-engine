#!/usr/bin/env bash
# nemo CLI + structured logging + live diagnostics harness tests.
#   1. opt: build/nemo (-O2, CPU + Metal) -> tests/test_diag.py full suite (chat REPL, bench,
#      JSONL schema, error paths, signals, summarizer math, tools/live_diag.sh, Metal)
#   2. san: build/nemo_san (ASan + UBSan) -> the engine-facing subset (--quick)
# SYNTHETIC mini-models only: build/diag_synth writes them under build/diag/ (CPU ~5 MB,
# metal-shaped ~18 MB, vision = metal-shaped + a 2-layer synthetic image tower); nothing
# opens weights/** or ~/Downloads/**. Root Makefile untouched.
# Parent wiring at merge:  test-diag: ; tests/run_diag.sh
#
# usage: tests/run_diag.sh [opt|san|all]     (default: all)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build"
SCRATCH="$BUILD/diag"
MODE="${1:-all}"
PY="${PYTHON:-python3}"

synth() {
  make -s -f "$ROOT/tests/diag.mk" diag-synth
  mkdir -p "$SCRATCH"
  rm -rf "$SCRATCH"/opt_* "$SCRATCH"/san_*
  "$BUILD/diag_synth" cpu "$SCRATCH/cpu"
  "$BUILD/diag_synth" metal "$SCRATCH/metal"
  "$BUILD/diag_synth" vision "$SCRATCH/vision"
}

case "$MODE" in
  opt)
    echo "== build nemo"
    make -s -f "$ROOT/tests/diag.mk" nemo
    synth
    echo "== run test_diag (opt)"
    "$PY" -I "$ROOT/tests/test_diag.py" --nemo "$BUILD/nemo" --scratch "$SCRATCH" --tag opt ;;
  san)
    echo "== build nemo_san"
    make -s -f "$ROOT/tests/diag.mk" nemo-san
    synth
    echo "== run test_diag (san, --quick)"
    "$PY" -I "$ROOT/tests/test_diag.py" --nemo "$BUILD/nemo_san" --scratch "$SCRATCH" --tag san --quick ;;
  all) "$0" opt && "$0" san ;;
  *) echo "usage: $0 [opt|san|all]" >&2; exit 2 ;;
esac
