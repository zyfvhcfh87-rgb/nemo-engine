#!/usr/bin/env bash
# nemo serve fuzz (docs/design-gui-app.md P4, §10.4). SYNTHETIC CPU model only (build/diag_synth);
# nothing opens weights/** or ~/Downloads/**. Root Makefile untouched.
#   san    1. build/test_serve_san fuzz: RequestParser::feed + JSON / pyjson parsers + the API
#             request mappers on 6000 deterministic random / mutated inputs (ASan + UBSan)
#          2. tests/fuzz_serve.py against build/nemo_san serve: deterministic black-box HTTP traffic
#             for NEMO_FUZZ_SECONDS (default 20) -- the process must survive, /health keep
#             answering, no 500s, SIGTERM -> 0, no sanitizer report on stderr
#   leaks  3. the same traffic for NEMO_FUZZ_LEAK_SECONDS (default 6) against a copy of build/nemo
#             signed with get-task-allow, then macOS `leaks` on the live process: 0 leaks
#             (LeakSanitizer is not available on darwin/arm64)
# NEMO_FUZZ_SEED (default 1) picks the case stream; NEMO_FUZZ_SECONDS=0 skips everything.
# Parent wiring at merge:  test-fuzz: ; tests/run_fuzz.sh
#
# usage: tests/run_fuzz.sh [san|leaks|all]     (default: all)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build"
MODE="${1:-all}"
PY="${PYTHON:-python3}"
SECS="${NEMO_FUZZ_SECONDS:-20}"
LEAK_SECS="${NEMO_FUZZ_LEAK_SECONDS:-6}"
SEED="${NEMO_FUZZ_SEED:-1}"
SCR="$BUILD/fuzz"
export ASAN_OPTIONS="${ASAN_OPTIONS:-abort_on_error=1:detect_leaks=0}"
export UBSAN_OPTIONS="${UBSAN_OPTIONS:-print_stacktrace=1:halt_on_error=1}"

if [ "$SECS" = "0" ]; then
  echo "== fuzz skipped (NEMO_FUZZ_SECONDS=0)"
  exit 0
fi

model() {
  make -s -f "$ROOT/tests/diag.mk" diag-synth
  if [ ! -f "$SCR/cpu/manifest.json" ]; then
    mkdir -p "$SCR"
    "$BUILD/diag_synth" cpu "$SCR/cpu" >/dev/null
  fi
}

run_san() {
  echo "== build test_serve_san + nemo_san"
  make -s -f "$ROOT/tests/serve.mk" test-serve-san-bin
  make -s -f "$ROOT/tests/diag.mk" nemo-san
  model
  echo "== unit fuzz (test_serve_san fuzz)"
  rm -rf "$SCR/unit"
  "$BUILD/test_serve_san" "$SCR/unit" fuzz
  echo "== black-box fuzz: nemo_san serve, ${SECS} s, seed $SEED"
  "$PY" -I "$ROOT/tests/fuzz_serve.py" --nemo "$BUILD/nemo_san" --model "$SCR/cpu" --scratch "$SCR" \
    --seconds "$SECS" --seed "$SEED" --tag san
}

run_leaks() {
  if ! command -v leaks >/dev/null 2>&1 || ! command -v codesign >/dev/null 2>&1; then
    echo "== leak check skipped (no leaks / codesign)"
    return 0
  fi
  echo "== build nemo"
  make -s -f "$ROOT/tests/diag.mk" nemo
  model
  # leaks can only read a process whose binary carries get-task-allow: sign a copy
  mkdir -p "$SCR/leaks"
  cp "$BUILD/nemo" "$SCR/leaks/nemo"
  cat > "$SCR/leaks/ent.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict><key>com.apple.security.get-task-allow</key><true/></dict></plist>
PLIST
  codesign -s - -f --entitlements "$SCR/leaks/ent.plist" "$SCR/leaks/nemo" 2>/dev/null
  echo "== leak check: nemo serve, ${LEAK_SECS} s of fuzz traffic, then leaks"
  "$PY" -I "$ROOT/tests/fuzz_serve.py" --nemo "$SCR/leaks/nemo" --model "$SCR/cpu" --scratch "$SCR" \
    --seconds "$LEAK_SECS" --seed "$((SEED + 1))" --tag leaks --leaks
}

case "$MODE" in
  san) run_san ;;
  leaks) run_leaks ;;
  all) run_san && run_leaks ;;
  *) echo "usage: $0 [san|leaks|all]" >&2; exit 2 ;;
esac
