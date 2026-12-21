#!/usr/bin/env bash
# expert_mma_ab.sh -- PARENT-RUN real-weight A/B of the tensor-unit routed experts
# (--mma-experts / --mma-experts-xs, docs/reports/REPORT-perf-expert-mma.md §7).
# Every nemo process goes through tools/realrun_lock.sh (one real-weight run at a time on this
# 64 GB Mac). Worktree-local arena snapshot only (never ~/.cache/nemo-engine's shared one).
# The weights are never opened by this script: it only checks that the files exist and refuses
# (exit 2) otherwise. --dry-run prints every command and runs nothing.
#
# One binary; the flag selects the path:
#   off  --mma-experts off                              grouped SIMD kernels (the reference; the CLI default is now 16)
#   on   --mma-experts $THR                             fp16 x, exact bf16 W, f32 accumulate
#   xs   --mma-experts $THR --mma-experts-xs on         x as fp16 hi + lo (~f32 inputs)
# Prompts: en = tools/mtp_prompt_en.txt (195 tok), code = tools/spec_prompt_code.txt (512),
#          rep = tools/spec_prompt_repeat.txt (290), r32k = README + docs/reports/REPORT-*.md +
#          src/core/model.cpp (generated once into $OUT/prompt_r32k.txt, cut to --prompt 32768).
# Modes:
#   snap      first run only: save the worktree-local snapshot ($SNAP) from code-512 (off)
#   calib     the default path untouched: BASE (git archive 09ed57e, see prep-base) dumps logits,
#             new --mma-experts off teacher-forces them (en / code / rep, 512 + 64 tok, temp 0).
#             Gate: argmax N/N and logits rel-L2 max 0 (bitwise) on every prompt.
#   numerics  off dumps (en / code / rep, --prompt 512 --tokens 64 --temp 0); on and xs
#             teacher-force: "[stats] logits vs ref": argmax agree, rel-L2 mean / median / max,
#             sampling TV mean / max, min flip margin.
#   greedy    free-running greedy (--tokens 128 --temp 0, --logits-dump) off / on / xs on en /
#             code / rep: token-stream hash + tools/logits_cmp.py (identical prefix, first
#             divergence, the reference's top-2 margin there).
#   kev       --kernel-events on --log-level debug, code-512 and en: off / on / xs ->
#             tools/kev_sum.py (per-op prefill GPU ms; "experts" is the routed-expert op).
#   timing    interleaved off / on / xs x3, code-512 and en (--tokens 8): prefill_ms, decode p50.
#   long      r32k: off dumps logits (--tokens 32), on teacher-forces; prefill_ms off / on x2
#             interleaved (--tokens 8); one kernel-events run each on the first 4096 tokens.
#   quality   tools/eval_quality.sh --mcq --variant on=... --variant xs=... (PPL corpus_en
#             ctx 2048 + MCQ), mean-NLL / accuracy delta table vs off (the base run).
#   all       snap calib numerics greedy kev timing long quality
#   prep-base build BASE from git archive 09ed57e into build/base_src (no weights involved)
#
# usage: tools/expert_mma_ab.sh [options] [MODE ...]      (default: snap numerics greedy kev timing)
#   --weights-dir DIR  (default $NEMO_WEIGHTS_DIR, else ~/nemo-engine/weights)
#   --nemo PATH        new binary (default build/nemo: make -f tests/diag.mk nemo)
#   --kernels-dir DIR  kernels for --nemo (default this worktree)
#   --base PATH        09ed57e binary for calib (default build/base_src/build/nemo)
#   --threshold N      --mma-experts N for on / xs (default 16)
#   --out DIR          results (default build/emma_ab)   --snap FILE (default build/emma_snap.bin)
#   --no-lock          skip tools/realrun_lock.sh (SYNTHETIC weights only)
#   --dry-run          print the commands, run nothing (still refuses, exit 2, if the weights are missing)
# exit: 0 ok | 1 a run failed | 2 usage / weights missing
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
W="${NEMO_WEIGHTS_DIR:-$HOME/nemo-engine/weights}"
NEMO="$ROOT/build/nemo"
KDIR="$ROOT"
BASE="$ROOT/build/base_src/build/nemo"
BASE_REV=09ed57e
THR=16
OUT="$ROOT/build/emma_ab"
SNAP="$ROOT/build/emma_snap.bin"
LOCK=1
DRY=0
MODES=()

die() { echo "expert_mma_ab: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --weights-dir) W="${2:?}"; shift 2 ;;
    --nemo) NEMO="${2:?}"; shift 2 ;;
    --kernels-dir) KDIR="${2:?}"; shift 2 ;;
    --base) BASE="${2:?}"; shift 2 ;;
    --threshold) THR="${2:?}"; shift 2 ;;
    --out) OUT="${2:?}"; shift 2 ;;
    --snap) SNAP="${2:?}"; shift 2 ;;
    --no-lock) LOCK=0; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,/^set -uo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    snap|calib|numerics|greedy|kev|timing|long|quality|prep-base) MODES+=("$1"); shift ;;
    all) MODES+=(snap calib numerics greedy kev timing long quality); shift ;;
    *) die "unknown option or mode '$1' (--help)" ;;
  esac
done
[ ${#MODES[@]} -gt 0 ] || MODES=(snap numerics greedy kev timing)
case "$THR" in ''|*[!0-9]*|0) die "--threshold must be a token count >= 1" ;; esac

# Existence checks only: this script never opens the checkpoint files itself.
weights_ok() {
  local f
  [ -d "$W" ] || return 1
  for f in manifest.json params.json tekken.json dense.bin experts.bin; do [ -f "$W/$f" ] || return 1; done
}
needs_weights=0
for m in "${MODES[@]}"; do [ "$m" = prep-base ] || needs_weights=1; done
if [ "$needs_weights" = 1 ] && ! weights_ok; then
  [ "$DRY" = 1 ] && echo "# expert_mma_ab dry run: weights $W MISSING"
  die "refusing: weights missing at $W (need manifest.json params.json tekken.json dense.bin experts.bin)"
fi

LOCKCMD=()
[ "$LOCK" = 1 ] && LOCKCMD=("$ROOT/tools/realrun_lock.sh")
V_off=(--mma-experts off)
V_on=(--mma-experts "$THR")
V_xs=(--mma-experts "$THR" --mma-experts-xs on)
pf() { case "$1" in en) echo "$ROOT/tools/mtp_prompt_en.txt" ;; code) echo "$ROOT/tools/spec_prompt_code.txt" ;;
       rep) echo "$ROOT/tools/spec_prompt_repeat.txt" ;; r32k) echo "$OUT/prompt_r32k.txt" ;; esac; }
COMMON=(bench --weights-dir "$W" --backend metal --mtp off)
SNAPRO=(--arena-warm-file "$SNAP" --arena-warm-save off)

# x LABEL BIN ARGS... : one locked nemo run, stdout / stderr to $OUT/LABEL.{out,err}
x() {
  local label="$1" bin="$2"; shift 2
  local kd=()
  [ "$bin" = "$NEMO" ] && kd=(--kernels-dir "$KDIR")
  local cmd=(${LOCKCMD[@]+"${LOCKCMD[@]}"} "$bin" "${COMMON[@]}" ${kd[@]+"${kd[@]}"} "$@")
  if [ "$DRY" = 1 ]; then printf '%q ' "${cmd[@]}"; echo "> $OUT/$label.out 2> $OUT/$label.err"; return 0; fi
  echo "== $(date +%H:%M:%S) $label" | tee -a "$OUT/log.txt"
  "${cmd[@]}" > "$OUT/$label.out" 2> "$OUT/$label.err" < /dev/null
  local rc=$?
  [ $rc -eq 0 ] || { echo "   ! $label exit $rc (see $OUT/$label.err)" | tee -a "$OUT/log.txt"; FAILED=1; }
  python3 -I -c 'import json,sys
try:
    j=json.loads(open(sys.argv[1]).read().strip().splitlines()[-1]); a=j.get("arena",{})
    print("   prefill_ms %.1f decode p50 %.2f misses %s prefilled %s" % (j.get("prefill_ms",-1), j.get("ms_per_token",{}).get("p50",-1), a.get("misses"), j.get("prefilled_tokens")))
except Exception as e: print("   (no json)", e)' "$OUT/$label.out" | tee -a "$OUT/log.txt"
  grep -h "logits vs ref" "$OUT/$label.out" "$OUT/$label.err" 2>/dev/null | sed "s/^/   /" | tee -a "$OUT/log.txt"
  return $rc
}
# dump LABEL PROMPT FILE ARGS... : the reference logits stream (kept; skipped when present)
dump() {
  local label="$1" p="$2" f="$3"; shift 3
  if [ "$DRY" = 0 ] && [ -s "$f" ]; then return 0; fi
  x "$label" "$@" --prompt-file "$(pf "$p")" --logits-dump "$f"
}
FAILED=0

m_prep_base() {
  local src="$ROOT/build/base_src"
  local cmd="rm -rf '$src' && mkdir -p '$src' && git -C '$ROOT' archive $BASE_REV | tar -x -C '$src' && make -s -f '$src/tests/diag.mk' nemo"
  if [ "$DRY" = 1 ]; then echo "$cmd"; return 0; fi
  bash -c "$cmd" || FAILED=1
}
m_snap() {
  if [ "$DRY" = 0 ] && [ -s "$SNAP" ]; then echo "   snapshot $SNAP present (kept)"; return 0; fi
  x snap_save "$NEMO" --prompt-file "$(pf code)" --prompt 512 --tokens 8 "${V_off[@]}" --arena-warm-file "$SNAP" --arena-warm-save on
}
NUM=(--prompt 512 --tokens 64 --temp 0)
m_calib() {
  if [ "$DRY" = 0 ] && [ ! -x "$BASE" ]; then echo "   ! calib needs $BASE (mode prep-base)" | tee -a "$OUT/log.txt"; FAILED=1; return; fi
  for p in en code rep; do
    dump "cal_base_$p" "$p" "$OUT/lg_base_$p.bin" "$BASE" "${NUM[@]}" "${SNAPRO[@]}"
    x "cal_off_$p" "$NEMO" --prompt-file "$(pf "$p")" "${NUM[@]}" "${SNAPRO[@]}" "${V_off[@]}" --logits-ref "$OUT/lg_base_$p.bin"
  done
}
m_numerics() {
  for p in en code rep; do
    dump "num_off_$p" "$p" "$OUT/lg_off_$p.bin" "$NEMO" "${NUM[@]}" "${SNAPRO[@]}" "${V_off[@]}"
    x "num_on_$p" "$NEMO" --prompt-file "$(pf "$p")" "${NUM[@]}" "${SNAPRO[@]}" "${V_on[@]}" --logits-ref "$OUT/lg_off_$p.bin"
    x "num_xs_$p" "$NEMO" --prompt-file "$(pf "$p")" "${NUM[@]}" "${SNAPRO[@]}" "${V_xs[@]}" --logits-ref "$OUT/lg_off_$p.bin"
  done
}
tok_hash() {   # FILE -> sha256 of the free-running token stream of a logits dump
  python3 -I -c 'import hashlib,struct,sys
f=open(sys.argv[1],"rb"); assert f.read(8)==b"NEMOLG1\0"; (v,)=struct.unpack("<i",f.read(4)); t=[]
while True:
    if len(f.read(4*v))<4*v: break
    b=f.read(4)
    if len(b)<4: break
    t.append(struct.unpack("<i",b)[0])
print(len(t), hashlib.sha256(struct.pack("<%di"%len(t),*t)).hexdigest()[:16])' "$1"
}
m_greedy() {
  local G=(--prompt 512 --tokens 128 --temp 0)
  for p in en code rep; do
    for v in off on xs; do
      local va="V_$v[@]"
      x "gr_${v}_$p" "$NEMO" --prompt-file "$(pf "$p")" "${G[@]}" "${SNAPRO[@]}" "${!va}" --logits-dump "$OUT/gr_${v}_$p.bin"
    done
    if [ "$DRY" = 1 ]; then
      echo "python3 -I $ROOT/tools/logits_cmp.py $OUT/gr_off_$p.bin $OUT/gr_on_$p.bin   # (and gr_xs_$p.bin); token hash per dump"
      continue
    fi
    for v in off on xs; do echo "   greedy $p $v: tokens/hash $(tok_hash "$OUT/gr_${v}_$p.bin")" | tee -a "$OUT/log.txt"; done
    for v in on xs; do
      python3 -I "$ROOT/tools/logits_cmp.py" "$OUT/gr_off_$p.bin" "$OUT/gr_${v}_$p.bin" 2>&1 | sed "s/^/   cmp $p off->$v: /" | tee -a "$OUT/log.txt"
    done
  done
}
m_kev() {
  for p in code en; do
    for v in off on xs; do
      local va="V_$v[@]"
      x "kev_${v}_$p" "$NEMO" --prompt-file "$(pf "$p")" --prompt 512 --tokens 8 "${SNAPRO[@]}" "${!va}" \
        --log-level debug --kernel-events on --log-file "$OUT/kev_${v}_$p.jsonl"
      if [ "$DRY" = 1 ]; then echo "python3 -I $ROOT/tools/kev_sum.py $OUT/kev_${v}_$p.jsonl"; continue; fi
      python3 -I "$ROOT/tools/kev_sum.py" "$OUT/kev_${v}_$p.jsonl" > "$OUT/kev_${v}_$p.txt" 2>&1
      echo "   kev $p $v:" | tee -a "$OUT/log.txt"; head -12 "$OUT/kev_${v}_$p.txt" | sed 's/^/     /' | tee -a "$OUT/log.txt"
    done
  done
}
m_timing() {
  for i in 1 2 3; do
    for p in code en; do
      for v in off on xs; do
        local va="V_$v[@]"
        x "t_${p}_${v}_$i" "$NEMO" --prompt-file "$(pf "$p")" --prompt 512 --tokens 8 "${SNAPRO[@]}" "${!va}" --log-level warn
      done
    done
  done
}
m_long() {
  if [ "$DRY" = 1 ]; then
    echo "cat README.md docs/reports/REPORT-*.md src/core/model.cpp > $OUT/prompt_r32k.txt   # (once, kept)"
  elif [ ! -s "$OUT/prompt_r32k.txt" ]; then
    (cd "$ROOT" && for f in README.md docs/reports/REPORT-*.md src/core/model.cpp; do cat "$f"; printf '\n\n---\n\n'; done) > "$OUT/prompt_r32k.txt"
  fi
  local LC=(--prompt 32768 --ctx 33024 --arena-warm off)
  dump long_off r32k "$OUT/lg_long_off.bin" "$NEMO" "${LC[@]}" --tokens 32 --temp 0 "${V_off[@]}"
  x long_on "$NEMO" --prompt-file "$(pf r32k)" "${LC[@]}" --tokens 32 --temp 0 "${V_on[@]}" --logits-ref "$OUT/lg_long_off.bin"
  for i in 1 2; do
    for v in off on; do
      local va="V_$v[@]"
      x "long_t_${v}_$i" "$NEMO" --prompt-file "$(pf r32k)" "${LC[@]}" --tokens 8 "${!va}" --log-level warn
    done
  done
  for v in off on; do
    local va="V_$v[@]"
    x "long_kev_$v" "$NEMO" --prompt-file "$(pf r32k)" --prompt 4096 --ctx 4352 --arena-warm off --tokens 8 "${!va}" \
      --log-level debug --kernel-events on --log-file "$OUT/long_kev_$v.jsonl"
    if [ "$DRY" = 1 ]; then echo "python3 -I $ROOT/tools/kev_sum.py $OUT/long_kev_$v.jsonl"; continue; fi
    python3 -I "$ROOT/tools/kev_sum.py" "$OUT/long_kev_$v.jsonl" > "$OUT/long_kev_$v.txt" 2>&1
    echo "   kev r32k-4096 $v:" | tee -a "$OUT/log.txt"; head -12 "$OUT/long_kev_$v.txt" | sed 's/^/     /' | tee -a "$OUT/log.txt"
  done
}
m_quality() {
  local q=("$ROOT/tools/eval_quality.sh" --weights-dir "$W" --nemo "$NEMO" --mcq --out "$OUT/quality"
           --base "--mma-experts off" --variant "on=--mma-experts $THR" --variant "xs=--mma-experts $THR --mma-experts-xs on")
  [ "$LOCK" = 1 ] || q+=(--no-lock)
  [ "$DRY" = 1 ] && q+=(--dry-run)
  # base run = --mma-experts off. No --mma-experts here: eval_quality.sh appends these flags
  # after each variant's, so a later --mma-experts would override the variants.
  q+=(-- --kernels-dir "$KDIR")
  if [ "$DRY" = 1 ]; then printf '%q ' "${q[@]}"; echo; "${q[@]}" | sed 's/^/#   /'; return 0; fi
  "${q[@]}" 2>&1 | tee -a "$OUT/log.txt" || FAILED=1
}

if [ "$DRY" = 1 ]; then
  echo "# expert_mma_ab dry run: weights $W (present), nemo $NEMO, base $BASE, threshold $THR, out $OUT, snapshot $SNAP"
  [ -x "$NEMO" ] || echo "make -f $ROOT/tests/diag.mk nemo"
else
  mkdir -p "$OUT" || exit 1
  [ -x "$NEMO" ] || make -s -f "$ROOT/tests/diag.mk" nemo || exit 1
fi
for m in "${MODES[@]}"; do
  [ "$DRY" = 1 ] && echo "# --- $m"
  case "$m" in
    prep-base) m_prep_base ;; snap) m_snap ;; calib) m_calib ;; numerics) m_numerics ;; greedy) m_greedy ;;
    kev) m_kev ;; timing) m_timing ;; long) m_long ;; quality) m_quality ;;
  esac
done
exit $FAILED
