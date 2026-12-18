#!/usr/bin/env bash
# prefill_mma_bench.sh -- the real-weight measurements of REPORT-prefill-mma.md, every run
# through tools/realrun_lock.sh (one lock hold per run, so other worktrees interleave).
#
#   tools/prefill_mma_bench.sh numerics|calib|xamax|kev|timing|chunk|all   [OUT dir, default build/pmma]
#
# Binaries: $BASE (default build/base_src/build/nemo = git archive b002680) and $NEW (default
# build/nemo; kernels from $NEW_ROOT, default this worktree). Freeze a copy (binary +
# kernels/) and point NEW / NEW_ROOT at it when editing while a measurement runs.
# Snapshots: worktree-local only (build/ab_snap.orig.bin = the restored "warm-ish" map; the
# prompt-hot maps are built from it by one saving run of the prompt). Never the shared
# ~/.cache/nemo-engine/arena-warmstart.bin.
#   numerics  per prompt (en / code / rep, --prompt 512 --tokens 64 --temp 0): base dumps its
#             logits stream (once; kept), new teacher-forces it (--logits-ref): argmax agreement
#             (= greedy transcript identity) and logits rel-L2.
#   calib     what the numerics mean, all on the three prompts:
#               new --mma-dense off              == base bitwise? (n = 1 / TB paths untouched)
#               new --mma-xs on                  x as fp16 hi + lo (int8 W rounding only)
#               --dense bf16 --dense-wide on     base TB vs new MMA with --mma-xs: every
#                                                projection f32-class, only summation order
#                                                differs -> the model's own noise floor
#             and (en) --dense bf16 --dense-wide off, the legacy path: new == base bitwise?
#   xamax     new binary, --dense-check: per-class input max |x| (fp16 headroom).
#   kev       new binary, --kernel-events on, code-512 on the restored snapshot -> $OUT/kev_new.jsonl
#   timing    interleaved base/new x3: (a) code-512 on the restored snapshot (--tokens 8);
#             (b) en / code prompt-hot (snapshot saved after that prompt; --tokens 64 -> decode p50).
#   chunk     new binary, code-512 restored snapshot, --chunk 64 / 128 / 256 interleaved x2.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
W=/Users/razvan-constantinbotezatu/nemo-engine/weights
BASE="${BASE:-build/base_src/build/nemo}"
NEW="${NEW:-build/nemo}"
NEW_ROOT="${NEW_ROOT:-$ROOT}"
OUT="${2:-build/pmma}"
mkdir -p "$OUT"
pf() { case "$1" in en) echo tools/mtp_prompt_en.txt ;; code) echo tools/spec_prompt_code.txt ;; rep) echo tools/spec_prompt_repeat.txt ;; esac; }   # (bash 3.2: no assoc arrays)
COMMON=(bench --weights-dir "$W" --backend metal --log-level warn --kernel-events off)
SNAP=(--arena-warm-file build/ab_snap.orig.bin --arena-warm-save off)
NUM=(--prompt 512 --tokens 64 --temp 0)

run() {   # label binary args...
  local label="$1" bin="$2"; shift 2
  local extra=(--log-level warn)
  [ "$bin" = "$NEW" ] && extra=(--kernels-dir "$NEW_ROOT")
  echo "== $(date +%H:%M:%S) $label" | tee -a "$OUT/log.txt"
  tools/realrun_lock.sh "$bin" "${COMMON[@]}" "${extra[@]}" "$@" > "$OUT/$label.out" 2> "$OUT/$label.err"
  local rc=$?
  local js; js=$(tail -1 "$OUT/$label.out")
  echo "$label rc=$rc $js" >> "$OUT/results.jsonl.txt"
  python3 -I -c 'import json,sys
try:
    j=json.loads(sys.argv[1]); a=j.get("arena",{})
    print("   prefill_ms %.1f decode p50 %.2f misses %s prefilled %s" % (j.get("prefill_ms",-1), j.get("ms_per_token",{}).get("p50",-1), a.get("misses"), j.get("prefilled_tokens")))
except Exception as e: print("   (no json)", e)' "$js" | tee -a "$OUT/log.txt"
}
refcheck() { grep -h "logits vs ref" "$OUT/$1.out" "$OUT/$1.err" | sed "s/^/   $1: /" | tee -a "$OUT/log.txt"; }
basedump() {   # label prompt file args...
  local label="$1" p="$2" f="$3"; shift 3
  [ -s "$f" ] || run "$label" "$BASE" --prompt-file "$(pf "$p")" "${NUM[@]}" "${SNAP[@]}" "$@" --logits-dump "$f"
}

numerics() {
  for p in en code rep; do
    basedump "num_base_$p" "$p" "$OUT/lg_base_$p.bin"
    run "num_new_$p" "$NEW" --prompt-file "$(pf $p)" "${NUM[@]}" "${SNAP[@]}" --logits-ref "$OUT/lg_base_$p.bin"
    refcheck "num_new_$p"
  done
}

calib() {
  for p in en code rep; do
    basedump "num_base_$p" "$p" "$OUT/lg_base_$p.bin"
    run "cal_off_$p" "$NEW" --prompt-file "$(pf $p)" "${NUM[@]}" "${SNAP[@]}" --mma-dense off --logits-ref "$OUT/lg_base_$p.bin"
    refcheck "cal_off_$p"
    run "cal_xs_$p" "$NEW" --prompt-file "$(pf $p)" "${NUM[@]}" "${SNAP[@]}" --mma-xs on --logits-ref "$OUT/lg_base_$p.bin"
    refcheck "cal_xs_$p"
    basedump "cal_base_bf16w_$p" "$p" "$OUT/lg_base_bf16w_$p.bin" --dense bf16 --dense-wide on
    run "cal_new_bf16w_$p" "$NEW" --prompt-file "$(pf $p)" "${NUM[@]}" "${SNAP[@]}" --dense bf16 --dense-wide on --mma-xs on \
        --logits-ref "$OUT/lg_base_bf16w_$p.bin"
    refcheck "cal_new_bf16w_$p"
  done
  basedump "cal_base_legacy_en" en "$OUT/lg_base_legacy_en.bin" --dense bf16 --dense-wide off
  run "cal_new_legacy_en" "$NEW" --prompt-file "$(pf en)" "${NUM[@]}" "${SNAP[@]}" --dense bf16 --dense-wide off \
      --logits-ref "$OUT/lg_base_legacy_en.bin"
  refcheck "cal_new_legacy_en"
}

xamax() {
  for p in code en; do
    run "xamax_$p" "$NEW" --prompt-file "$(pf $p)" --prompt 512 --tokens 4 --temp 0 --dense-check "${SNAP[@]}"
    grep -h "dense-check" "$OUT/xamax_$p.out" "$OUT/xamax_$p.err" | tee -a "$OUT/log.txt"
  done
}

kev() {
  rm -f "$OUT/kev_new.jsonl"
  tools/realrun_lock.sh "$NEW" bench --weights-dir "$W" --backend metal --kernels-dir "$NEW_ROOT" --prompt-file "$(pf code)" \
      --prompt 512 --tokens 8 --log-level debug --kernel-events on --log-file "$OUT/kev_new.jsonl" "${SNAP[@]}" \
      > "$OUT/kev_new.out" 2> "$OUT/kev_new.err"
  echo "== $(date +%H:%M:%S) kev rc=$?" | tee -a "$OUT/log.txt"
}

timing() {
  for i in 1 2 3; do
    run "a_base_$i" "$BASE" --prompt-file "$(pf code)" --prompt 512 --tokens 8 "${SNAP[@]}"
    run "a_new_$i" "$NEW" --prompt-file "$(pf code)" --prompt 512 --tokens 8 "${SNAP[@]}"
  done
  for p in en code; do
    cp build/ab_snap.orig.bin "build/ab_snap_hot_$p.bin"
    run "hot_prep_$p" "$NEW" --prompt-file "$(pf $p)" --prompt 512 --tokens 8 --arena-warm-file "build/ab_snap_hot_$p.bin" --arena-warm-save on
    for i in 1 2 3; do
      run "b_${p}_base_$i" "$BASE" --prompt-file "$(pf $p)" --prompt 512 --tokens 64 --arena-warm-file "build/ab_snap_hot_$p.bin" --arena-warm-save off
      run "b_${p}_new_$i" "$NEW" --prompt-file "$(pf $p)" --prompt 512 --tokens 64 --arena-warm-file "build/ab_snap_hot_$p.bin" --arena-warm-save off
    done
  done
}

chunk() {
  for i in 1 2; do
    for c in 64 128 256; do
      run "chunk${c}_$i" "$NEW" --prompt-file "$(pf code)" --prompt 512 --tokens 8 --chunk "$c" "${SNAP[@]}"
    done
  done
}

for mode in ${1:-all}; do
  case "$mode" in
    numerics) numerics ;;
    calib) calib ;;
    xamax) xamax ;;
    kev) kev ;;
    timing) timing ;;
    chunk) chunk ;;
    all) numerics; calib; xamax; kev; timing; chunk ;;
    *) echo "usage: $0 'numerics|calib|xamax|kev|timing|chunk|all ...' [out]" >&2; exit 2 ;;
  esac
done
