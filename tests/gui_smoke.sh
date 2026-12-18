#!/usr/bin/env bash
# Headless GUI smoke (docs/design-gui-app.md P3): NemoKit.ServerProcess + AdminClient + the §1
# state machine driving `nemo serve` on SYNTHETIC models (build/diag_synth): start → ready →
# /admin/status → /admin/events → 1-token chat → PUT /admin/config → unload/load → graceful stop;
# lazy start + POST /admin/shutdown; port busy (exit 3); missing weights (exit 1); and the
# assembled bundle (Contents/Helpers/nemo + Contents/Resources kernels on the metal synthetic
# model). No display needed; the GUI app itself is never launched (with default settings it
# would load the real weights — that is the parent's manual pass). Nothing opens weights/**,
# the real tekken.json / params.json / manifest.json or ~/Downloads/**; warm start stays off.
#
# usage: tests/gui_smoke.sh             scripts/build_gui.sh --check (build + swift test + this smoke)
#        tests/gui_smoke.sh --run-only  just the smoke (needs build/nemo; uses build/NemoEngine.app if present)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build"

if [ "${1:-}" != "--run-only" ]; then
  exec "$ROOT/scripts/build_gui.sh" --check
fi

make -s -f "$ROOT/tests/diag.mk" nemo diag-synth
swift build -c release --package-path "$ROOT/gui" --product nemo-gui-smoke >/dev/null
SMOKE="$(swift build -c release --package-path "$ROOT/gui" --show-bin-path)/nemo-gui-smoke"
SCR="$BUILD/gui_smoke"
rm -rf "$SCR"
mkdir -p "$SCR/run"
# P4: the spawned servers inherit these: a private server.lock + dev lockdir, never the app's
# ~/Library/Application Support/NemoEngine/server.lock or ~/nemo-engine/.realrun.lockdir
export NEMO_LOCK_FILE="$SCR/run/server.lock" NEMO_DEV_LOCK_DIR="$SCR/run/devlock.lockdir"
"$BUILD/diag_synth" cpu "$SCR/cpu" >/dev/null
EXTRA=()
if [ -d "$BUILD/NemoEngine.app" ]; then
  "$BUILD/diag_synth" metal "$SCR/metal" >/dev/null
  EXTRA=(--app "$BUILD/NemoEngine.app" --metal-model "$SCR/metal")
else
  echo "(no build/NemoEngine.app: bundle case skipped — run scripts/build_gui.sh first)"
fi
"$SMOKE" --nemo "$BUILD/nemo" --model "$SCR/cpu" --scratch "$SCR/run" ${EXTRA[@]+"${EXTRA[@]}"}
