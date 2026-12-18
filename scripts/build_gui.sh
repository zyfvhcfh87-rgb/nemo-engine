#!/usr/bin/env bash
# Builds build/NemoEngine.app (docs/design-gui-app.md §6, §11 version identity):
#   1. make -f tests/diag.mk nemo                        (the engine: build/nemo)
#   2. swift build -c release --package-path gui         (NemoEngine GUI + nemo-gui-smoke)
#   3. assemble build/NemoEngine.app:
#        Contents/MacOS/NemoEngine        the SwiftUI app
#        Contents/Helpers/nemo            the engine (spawned as `nemo serve`)
#        Contents/Resources/kernels/**    the Metal kernel sources (compiled at start; the app passes
#                                         --kernels-dir Contents/Resources, the engine reads
#                                         <root>/kernels/<group>/*.metal)
#        Contents/Info.plist              local.nemo.engine, LSUIElement, LSMinimumSystemVersion 15.0,
#                                         CFBundleShortVersionString = VERSION, NemoBuildCommit = git short
#                                         hash (+ -dirty)
#   4. ad-hoc signature: codesign --force --deep -s -
#
# usage: scripts/build_gui.sh            build + assemble + sign
#        scripts/build_gui.sh --check    the above, then `swift test` and the headless smoke
#                                        (tests/gui_smoke.sh --run-only: synthetic models only);
#                                        exits non-zero on any failure
# The root Makefile is untouched. Suggested wiring: `gui: ; scripts/build_gui.sh` and
# `test-gui: ; scripts/build_gui.sh --check`.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build"
APP="$BUILD/NemoEngine.app"
CHECK=0
case "${1:-}" in
  "") ;;
  --check) CHECK=1 ;;
  -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
  *) echo "usage: $0 [--check]" >&2; exit 2 ;;
esac

step() { echo "== $*"; }

step "engine: make -f tests/diag.mk nemo"
make -s -f "$ROOT/tests/diag.mk" nemo

step "gui: swift build -c release --package-path gui"
swift build -c release --package-path "$ROOT/gui"
BIN="$(swift build -c release --package-path "$ROOT/gui" --show-bin-path)"

VERSION="$(tr -d '[:space:]' < "$ROOT/VERSION")"
COMMIT="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
if [ "$COMMIT" != unknown ] && [ -n "$(git -C "$ROOT" status --porcelain 2>/dev/null)" ]; then COMMIT="$COMMIT-dirty"; fi
BUILDNUM="$(git -C "$ROOT" rev-list --count HEAD 2>/dev/null || echo 1)"
[[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "VERSION must be x.y.z (got '$VERSION')" >&2; exit 1; }

step "assemble $APP ($VERSION, $COMMIT)"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Helpers" "$APP/Contents/Resources"
cp "$BIN/NemoEngine" "$APP/Contents/MacOS/NemoEngine"
cp "$BUILD/nemo" "$APP/Contents/Helpers/nemo"
( cd "$ROOT" && find kernels -type f -name '*.metal' ) | while read -r k; do
  mkdir -p "$APP/Contents/Resources/$(dirname "$k")"
  cp "$ROOT/$k" "$APP/Contents/Resources/$k"
done
sed -e "s/__VERSION__/$VERSION/" -e "s/__BUILD__/$BUILDNUM/" -e "s/__COMMIT__/$COMMIT/" \
  "$ROOT/gui/Resources/Info.plist" > "$APP/Contents/Info.plist"
plutil -lint -s "$APP/Contents/Info.plist"
printf 'APPL????' > "$APP/Contents/PkgInfo"
for k in backend/backend_kernels backend/glue_kernels backend/mma_kernels dsa/dsa_kernels gdp/gdp_kernels \
         mxfp4/mxfp4_kernels vision/vision_kernels; do
  [ -f "$APP/Contents/Resources/kernels/$k.metal" ] || { echo "missing kernel source kernels/$k.metal" >&2; exit 1; }
done

step "codesign (ad-hoc)"
codesign --force --deep -s - "$APP"
codesign --verify --deep --strict "$APP"
echo "built $APP"

if [ "$CHECK" = 1 ]; then
  step "swift test --package-path gui"
  swift test --package-path "$ROOT/gui"
  step "headless smoke"
  "$ROOT/tests/gui_smoke.sh" --run-only
  echo "build_gui --check: OK"
fi
