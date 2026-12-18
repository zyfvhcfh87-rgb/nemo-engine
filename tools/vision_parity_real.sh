#!/usr/bin/env bash
# vision_parity_real.sh -- the issue #5 real-weight vision parity run (docs/research/vision-parity.md).
# For each test image: `nemo vision` (Metal by default) and then the independent Python
# reference (tools/vision_parity.py, f64 + bf16-emulation floor). Each image runs as one
# process under tools/realrun_lock.sh. Prints one compact JSON row per image; the full
# summaries go to OUT/<image>.parity.json.
#
# usage: tools/vision_parity_real.sh [WEIGHTS_DIR] [OUT_DIR]
#   WEIGHTS_DIR  default ~/nemo-engine/weights
#   OUT_DIR      default /tmp/vparity
# env: VPY      python with numpy + Pillow (+ opencv-python-headless)
#               (default ~/.hermes/cache/scratch/vparity/venv/bin/python)
#      NEMO     nemo binary (default build/nemo; build it with: make -f tests/diag.mk nemo)
#      BACKEND  metal | cpu (default metal)
#      LOCK     lock wrapper (default tools/realrun_lock.sh; LOCK= disables it, synthetic dry runs only)
#      PHOTO    source photo for the image set (default: the macOS "Valley Light" thumbnail, 356x356)
#      IMAGES   space-separated image paths to use instead of generating the set
#      EXTRA    extra vision_parity.py flags (e.g. "--precision f32" or "--dump-stages /tmp/st")
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
W="${1:-$HOME/nemo-engine/weights}"
OUT="${2:-/tmp/vparity}"
VPY="${VPY:-$HOME/.hermes/cache/scratch/vparity/venv/bin/python}"
NEMO="${NEMO:-$ROOT/build/nemo}"
BACKEND="${BACKEND:-metal}"
LOCK="${LOCK-$ROOT/tools/realrun_lock.sh}"
TOOL="$ROOT/tools/vision_parity.py"

[ -x "$VPY" ] || { echo "no python at $VPY (see docs/research/vision-parity.md: venv)" >&2; exit 2; }
[ -x "$NEMO" ] || { echo "no nemo at $NEMO (make -f tests/diag.mk nemo)" >&2; exit 2; }
"$VPY" -I -c "import numpy, PIL" || { echo "$VPY lacks numpy/Pillow" >&2; exit 2; }
mkdir -p "$OUT"

if [ -n "${IMAGES:-}" ]; then
  read -r -a imgs <<< "$IMAGES"
else
  "$VPY" -I "$TOOL" --make-test-images "$OUT/img" ${PHOTO:+--photo "$PHOTO"} > "$OUT/test_images.json"
  imgs=("$OUT"/img/photo.png "$OUT"/img/photo.jpg "$OUT"/img/alpha.png "$OUT"/img/wide_2400x300.png \
        "$OUT"/img/small_61x37.png "$OUT"/img/solid_28x28.png)
fi

rc=0
for img in "${imgs[@]}"; do
  b="$(basename "$img")"
  runs=("plain")
  # JPEG: PIL (mistral-common) and ImageIO (the engine) decoders differ by a few levels. The
  # --sips row decodes the way the engine does, so it isolates the tower; the plain row
  # measures the decoder gap.
  # The plain JPEG row is informational (decoder_gap) and does not set the exit code.
  case "$b" in *.jpg|*.jpeg|*.JPG|*.JPEG) runs=("decoder_gap" "sips") ;; esac
  for mode in "${runs[@]}"; do
    flag=""; tag="$b"
    [ "$mode" = sips ] && { flag="--sips"; tag="$b+sips"; }
    [ "$mode" = decoder_gap ] && tag="$b(PIL-decoded,info)"
    set +e
    # shellcheck disable=SC2086
    line="$(${LOCK:+"$LOCK"} "$VPY" -I "$TOOL" --weights-dir "$W" --image "$img" --nemo "$NEMO" --backend "$BACKEND" \
              $flag ${EXTRA:-} --json-out "$OUT/$tag.parity.json" --quiet | tail -1)"
    r=$?
    set -e
    if [ "$mode" != decoder_gap ] && [ $r -gt $rc ]; then rc=$r; fi
    echo "$line" | jq -c --arg i "$tag" --argjson rc "$r" \
      '{img: $i, rc: $rc, verdict, tokens: .grid.tokens, rel_l2: .compare.rel_l2, cosine: .compare.cosine,
        worst_tok: .compare.token_rel_l2.worst, bf16_floor: .bf16_floor.rel_l2, fp16_ok: .activations.fp16_range_ok,
        nemo_encode_ms: .nemo_vision.encode_ms, ref_s: .reference.wall_s, error}' 2>/dev/null || echo "$tag: $line"
  done
done
echo "summaries: $OUT/*.parity.json   (exit $rc)"
exit $rc
