#!/usr/bin/env bash
# prefill_block_ab.sh -- block prefill round (docs/reports/REPORT-prefill-block.md): real-text A/B of
# --prefill-block. PARENT-RUN on REAL weights: one process at a time, every bench through
# tools/realrun_lock.sh; ~10-15 min for the defaults. Quit other model runners first: they take the
# memory and the SSD this measures.
#
#   1. builds a real-text prompt file (README + docs/reports/*.md) unless --prompt-file is given;
#   2. one uncounted warm-up run (--no-warmup skips it), then the variants INTERLEAVED per rep:
#        base    64-token chunks (block 0)          b512 / b1024 / b2048 / b4096   --prefill-block N
#        mma     64-token chunks, MMA              b1024mma   current CLI reference for bNmma
#        b2048mma   --prefill-block 2048 --mma-experts 16
#      cold arena each run (--no-arena-warm), so the runs compare and the user's snapshot is untouched;
#   3. OUT/summary.txt: prefill tok/s per rep, ratio to the same rep's reference, GB read during the
#      prefill, decode tok/s right after it, generated ids == reference, verdict.
#      KEEP: every rep >= 1.15 x its reference, ids equal, decode >= 0.97 x. ids must be equal: the
#      block path is bitwise the chunked one (mma: with a last piece of >= 16 tokens, which the
#      default --prompt, a multiple of the chunk, guarantees).
#
# Weights are never opened by this script: it only checks that the files exist. --dry-run prints the
# commands (no weights or binary needed).
#
# usage: tools/prefill_block_ab.sh [options] [-- extra nemo bench args]
#   --weights-dir DIR   (default <repo>/weights, else ~/nemo-engine/weights)
#   --nemo PATH         (default <repo>/build/nemo)     --backend metal|cpu (default metal)
#   --prompt N          (default 8192)                  --tokens N (default 64)
#   --prompt-file F     ("none" = the built-in synthetic prompt)
#   --ctx N             (default 16384)                 --arena-mb N (default 24576)
#   --reps N            (default 2)                     --variants a,b,..
#   --out DIR           (default <repo>/build/prefill_block_ab)
#   --no-warmup | --no-lock (SYNTHETIC weights only) | --dry-run
set -o pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NEMO="$ROOT/build/nemo"; W=""; BACKEND=metal; OUT="$ROOT/build/prefill_block_ab"
PROMPT=8192; PFILE=""; TOKENS=64; CTX=16384; ARENA=24576; REPS=2; LOCK=1; DRY=0; WARM=1
VARIANTS="base b512 b1024 b2048 b4096 mma b1024mma b2048mma"
EXTRA=()
die() { echo "prefill_block_ab: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --weights-dir) W="$2"; shift ;;
    --nemo) NEMO="$2"; shift ;;
    --backend) BACKEND="$2"; shift ;;
    --prompt) PROMPT="$2"; shift ;;
    --prompt-file) PFILE="$2"; shift ;;
    --tokens) TOKENS="$2"; shift ;;
    --ctx) CTX="$2"; shift ;;
    --arena-mb) ARENA="$2"; shift ;;
    --reps) REPS="$2"; shift ;;
    --variants) VARIANTS="${2//,/ }"; shift ;;
    --out) OUT="$2"; shift ;;
    --no-lock) LOCK=0 ;;
    --no-warmup) WARM=0 ;;
    --dry-run) DRY=1 ;;
    --) shift; EXTRA=("$@"); break ;;
    -h|--help) sed -n '2,/^set -o/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown option '$1' (--help)" ;;
  esac
  shift
done
[ -n "$W" ] || { if [ -d "$ROOT/weights" ]; then W="$ROOT/weights"; else W="$HOME/nemo-engine/weights"; fi; }
case "$BACKEND" in metal|cpu) ;; *) die "--backend metal|cpu" ;; esac
for v in "$PROMPT" "$TOKENS" "$CTX" "$ARENA" "$REPS"; do case "$v" in ''|*[!0-9]*) die "numeric options take integers" ;; esac; done
[ "$REPS" -ge 1 ] || die "--reps must be >= 1"
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac

flags_of() {   # sets F
  case "$1" in
    base) F=(--prefill-block 0 --mma-experts off) ;;
    mma) F=(--prefill-block 0 --mma-experts 16) ;;
    b*mma) local n="${1#b}"; n="${n%mma}"; case "$n" in ''|*[!0-9]*) return 1 ;; esac; F=(--prefill-block "$n" --mma-experts 16) ;;
    b*) case "${1#b}" in ''|*[!0-9]*) return 1 ;; esac; F=(--prefill-block "${1#b}" --mma-experts off) ;;
    *) return 1 ;;
  esac
}
ORDERED=(base)
for v in $VARIANTS; do
  flags_of "$v" || die "unknown variant '$v' (base, mma, bN, bNmma)"
  case "$v" in b*mma)
    for ref in mma b1024mma; do
      case " ${ORDERED[*]} " in *" $ref "*) ;; *) ORDERED+=("$ref") ;; esac
    done ;;
  esac
  case " ${ORDERED[*]} " in *" $v "*) ;; *) ORDERED+=("$v") ;; esac
done

[ -n "$PFILE" ] || PFILE="$OUT/real_prompt.txt"
bench() {   # name rep flags... -> CMD
  local name="$1" rep="$2"; shift 2
  CMD=()
  [ "$LOCK" = 1 ] && CMD+=("$ROOT/tools/realrun_lock.sh")
  CMD+=("$NEMO" bench --weights-dir "$W" --backend "$BACKEND")
  [ "$PFILE" = none ] || CMD+=(--prompt-file "$PFILE")
  CMD+=(--prompt "$PROMPT" --tokens "$TOKENS" --temp 0 --mtp off --ctx "$CTX" --arena-mb "$ARENA" --no-arena-warm
        --log-level info --log-file "$OUT/$name.$rep.jsonl" --summary-file "$OUT/$name.$rep.json" "$@" ${EXTRA[@]+"${EXTRA[@]}"})
}

echo "prefill_block_ab: weights $W, backend $BACKEND, prompt $PROMPT, ctx $CTX, arena $ARENA MiB, reps $REPS"
echo "  order per rep: ${ORDERED[*]}   out: $OUT"
if [ "$DRY" = 1 ]; then
  [ "$WARM" = 1 ] && { bench warmup 0; printf '%q ' "${CMD[@]}"; echo; }
  for r in $(seq 1 "$REPS"); do for v in "${ORDERED[@]}"; do flags_of "$v"; bench "$v" "$r" ${F[@]+"${F[@]}"}; printf '%q ' "${CMD[@]}"; echo; done; done
  exit 0
fi

# refuse unless the weights exist (existence only; never opened here)
for f in params.json manifest.json dense.bin experts.bin tekken.json; do
  [ -e "$W/$f" ] || die "weights missing: $W/$f (nothing run)"
done
[ -x "$NEMO" ] || die "no nemo binary at $NEMO (make -f tests/diag.mk nemo)"
mkdir -p "$OUT" || die "cannot create $OUT"
if [ "$PFILE" = "$OUT/real_prompt.txt" ] && [ ! -s "$PFILE" ]; then
  { cat "$ROOT/README.md"; for f in "$ROOT"/docs/reports/*.md; do printf '\n\n---\n\n'; cat "$f"; done; } > "$PFILE" ||
    die "cannot write $PFILE"
fi
run() {   # name rep
  rm -f "$OUT/$1.$2.jsonl" "$OUT/$1.$2.json"
  echo "+ ${CMD[*]}"
  "${CMD[@]}" > "$OUT/$1.$2.out" 2>&1 || { echo "  $1 rep $2 FAILED (see $OUT/$1.$2.out)"; return 1; }
}
FAILED=0
if [ "$WARM" = 1 ]; then bench warmup 0; run warmup 0 || true; fi
for r in $(seq 1 "$REPS"); do
  for v in "${ORDERED[@]}"; do flags_of "$v"; bench "$v" "$r" ${F[@]+"${F[@]}"}; run "$v" "$r" || FAILED=1; done
done

python3 -I - "$OUT" "$REPS" "${ORDERED[@]}" <<'EOF' | tee "$OUT/summary.txt"
import json, os, sys
out, reps, variants = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
def load(v, r):
    try:
        s = json.load(open(os.path.join(out, f"{v}.{r}.json")))
        pre, ids, active, block = None, [], None, None
        for line in open(os.path.join(out, f"{v}.{r}.jsonl"), encoding="utf-8"):
            e = json.loads(line)
            if e.get("ev") == "init":
                active = e.get("arena", {}).get("mma_experts_active")
                block = e["prefill_block"]
            elif e.get("ev") == "phase" and e.get("name") == "prefill":
                pre = e.get("arena", {})
                ids.append(e["first_token"])
            elif e.get("ev") == "token":
                ids.extend(e["ids"])
        want = 0 if v in ("base", "mma") else int(v[1:].split("mma")[0])
        if block != want:
            print(f"{v} rep {r}: expected block {want}, got {block}")
            return None
        if (pre is None or not ids or len(ids) != s["generated_tokens"] or s["status"] != "ok"
                or s["errors"] or s["arena"]["io_errors"] or s["arena_budget"]["clamped"]):
            return None
        if s["backend"] == "metal" and active != (16 if v.endswith("mma") else 0):
            print(f"{v} rep {r}: unexpected MMA threshold {active}")
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return {"tok_s": s["prefill_tok_s"], "dec": s["decode_tok_s"], "gb": pre.get("bytes_read", 0) / 1e9, "ids": ids}
res = {v: [load(v, r) for r in range(1, reps + 1)] for v in variants}
print(f"{'variant':<9} {'ref':<9} {'prefill tok/s (reps)':<24} {'x ref':<16} {'GB read':>8} {'decode tok/s':<18} {'x ref':<16} {'ids==ref':>8}  verdict")
invalid = False
for v in variants:
    rv = "base"
    if v.startswith("b") and v.endswith("mma"):
        rv = "mma" if v == "b1024mma" else "b1024mma"
    rs, ref = res[v], res[rv]
    if not all(rs) or not all(ref):
        print(f"{v:<9} (missing or invalid result)")
        invalid = True
        continue
    ratio = lambda k: [x[k] / y[k] if y[k] else 0.0 for x, y in zip(rs, ref)]
    pr, dr = ratio("tok_s"), ratio("dec")
    ids_ok = all(x["ids"] == y["ids"] for x, y in zip(rs, ref))
    if any(x["ids"] != rs[0]["ids"] for x in rs):
        verdict = "UNSTABLE IDS"
        invalid = True
    elif v == "mma":
        verdict = "control (ids may differ from SIMD)"
    elif not ids_ok:
        verdict = "IDS DIFFER"
        invalid = True
    elif v in ("base", "b1024mma"):
        verdict = "ref"
    else:
        verdict = "KEEP" if min(pr) >= 1.15 and min(dr) >= 0.97 else "drop"
    f = lambda xs, p: " / ".join(p % x for x in xs)
    print(f"{v:<9} {rv:<9} {f([x['tok_s'] for x in rs], '%.1f'):<24} {f(pr, '%.2f'):<16} {rs[0]['gb']:>8.2f} "
          f"{f([x['dec'] for x in rs], '%.1f'):<18} {f(dr, '%.2f'):<16} {str(ids_ok):>8}  {verdict}")
print("KEEP: each rep prefill >= 1.15 x, decode >= 0.97 x, all ids including first equal to same-route reference.")
sys.exit(int(invalid))
EOF
if [ $? -ne 0 ]; then FAILED=1; fi
exit $FAILED
