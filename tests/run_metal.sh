#!/usr/bin/env bash
# Metal backend tests: builds and runs tests/test_metal_equiv.cpp twice
#   1. -O2                        (build/test_metal_equiv)
#   2. ASan + UBSan, -O1 -g       (build/test_metal_equiv_san) -- covers every C++ part,
#      including the ObjC++ backend (src/core/backend_metal.mm) and the host glue.
# SYNTHETIC models only: the test writes random weights in the native layout under
# build/metal/ (largest file ~16 MB) and never opens weights/** or ~/Downloads/**.
# The root Makefile is untouched. Parent wiring at merge:
#   test-metal: ; tests/run_metal.sh
#
# usage: tests/run_metal.sh [opt|san|all]     (default: all)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build"
CXX="${CXX:-clang++}"
MODE="${1:-all}"

SRC=(
  src/core/weights.cpp src/core/router.cpp src/core/arena.cpp src/core/kvcache.cpp
  src/core/sampler.cpp src/core/mtp.cpp src/core/cpu_ops.cpp src/core/schedule.cpp
  src/core/model.cpp src/core/prefix_state.cpp src/core/backend_cpu.cpp src/core/backend_metal.mm
  src/core/vision.cpp src/core/image_io.cpp src/core/image_io.mm
  tests/test_metal_equiv.cpp
)
SRC=("${SRC[@]/#/$ROOT/}")
# -ffp-contract=off: same CPU rounding as tests/run_orchestrator.sh (bitwise CPU golden).
# NEMO_SOURCE_ROOT: where the backend finds kernels/*/*.metal (compiled at runtime).
FLAGS=(-std=c++17 -Wall -Wextra -Wpedantic -Wshadow -Werror -ffp-contract=off -pthread -fobjc-arc
       -DNEMO_METAL "-DNEMO_SOURCE_ROOT=\"$ROOT\"" -I"$ROOT/src" -I"$ROOT/tests"
       -framework Foundation -framework Metal -framework ImageIO -framework CoreGraphics)

mkdir -p "$BUILD/metal"

build_run() {
  local name="$1"; shift
  echo "== build $name"
  "$CXX" "${FLAGS[@]}" "$@" "${SRC[@]}" -o "$BUILD/$name"
  echo "== run $name"
  ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
    "$BUILD/$name" "$BUILD/metal"
}

case "$MODE" in
  opt) build_run test_metal_equiv -O2 ;;
  san) build_run test_metal_equiv_san -O1 -g -fno-omit-frame-pointer \
         -fsanitize=address,undefined,float-divide-by-zero -fno-sanitize-recover=all ;;
  all) "$0" opt && "$0" san ;;
  *) echo "usage: $0 [opt|san|all]" >&2; exit 2 ;;
esac
