#!/usr/bin/env bash
# Orchestrator tests: builds and runs tests/test_orchestrator.cpp twice
#   1. -O2                        (build/test_orchestrator)
#   2. ASan + UBSan, -O1 -g       (build/test_orchestrator_san)
# SYNTHETIC mini-model only: the test writes random weights in the native layout
# (dense.bin / experts.bin / manifest.json / params.json, plus a synthetic tekken.json)
# under build/orch/ and never opens weights/** or ~/Downloads/NemoChonkNano/**.
# The root Makefile is untouched. Parent wiring at merge:
#   test-orchestrator: ; tests/run_orchestrator.sh
#
# usage: tests/run_orchestrator.sh [opt|san|all]     (default: all)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build"
CXX="${CXX:-clang++}"
MODE="${1:-all}"

SRC=(
  src/core/weights.cpp src/core/router.cpp src/core/arena.cpp src/core/kvcache.cpp
  src/core/sampler.cpp src/core/mtp.cpp src/core/cpu_ops.cpp src/core/schedule.cpp
  src/core/model.cpp src/core/backend_cpu.cpp src/core/chat_template.cpp src/tokenizer/nemo_tokenizer.cpp
  src/core/vision.cpp src/core/image_io.cpp
  tests/test_orchestrator.cpp
)
SRC=("${SRC[@]/#/$ROOT/}")
# -ffp-contract=off: no FMA contraction, so the model and the in-test reference round
# identically regardless of how the optimizer inlines the shared ops.
FLAGS=(-std=c++17 -Wall -Wextra -Wpedantic -Wshadow -Werror -ffp-contract=off -pthread
       -I"$ROOT/src" -I"$ROOT/tests")

mkdir -p "$BUILD/orch"

build_run() {
  local name="$1"; shift
  echo "== build $name"
  "$CXX" "${FLAGS[@]}" "$@" "${SRC[@]}" -o "$BUILD/$name"
  echo "== run $name"
  ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
    "$BUILD/$name" "$BUILD/orch"
}

case "$MODE" in
  opt) build_run test_orchestrator -O2 ;;
  san) build_run test_orchestrator_san -O1 -g -fno-omit-frame-pointer \
         -fsanitize=address,undefined,float-divide-by-zero -fno-sanitize-recover=all ;;
  all) "$0" opt && "$0" san ;;
  *) echo "usage: $0 [opt|san|all]" >&2; exit 2 ;;
esac
