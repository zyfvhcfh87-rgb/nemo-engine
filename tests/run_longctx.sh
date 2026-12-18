#!/usr/bin/env bash
# Long-context validation (issue #2): builds and runs tests/test_longctx.cpp twice
#   1. -O2                        (build/test_longctx)       full shapes, CPU + Metal
#   2. ASan + UBSan, -O1 -g       (build/test_longctx_san)   --quick shapes (same sections)
# SYNTHETIC tensors / mini-models only (scratch: build/longctx/, largest buffer ~17 MB);
# never opens weights/**, a real tekken.json / params.json / manifest.json or ~/Downloads/**.
# The root Makefile is untouched. Parent wiring at merge:
#   test-longctx: ; tests/run_longctx.sh
#
# usage: tests/run_longctx.sh [opt|san|all]     (default: all)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-all}"

case "$MODE" in
  opt) echo "== build + run test_longctx (opt)"; make -s -f "$ROOT/tests/longctx.mk" test-longctx ;;
  san) echo "== build + run test_longctx_san (ASan + UBSan, --quick)"; make -s -f "$ROOT/tests/longctx.mk" test-longctx-san ;;
  all) "$0" opt && "$0" san ;;
  *) echo "usage: $0 [opt|san|all]" >&2; exit 2 ;;
esac
