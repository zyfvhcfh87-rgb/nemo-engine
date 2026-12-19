#!/usr/bin/env bash
# prefetch_budget_ab.sh -- perf2-prefetch-budget round (docs/reports/REPORT-perf2-prefetch-budget.md §6):
# real-text prefill A/B of the prefetch-selection controls: vote threshold, top-B target cap, the new
# vote-ordered READ budget (--prefetch-budget), the demote off switch, cache-only MTP rows and a
# larger chunk with a threshold. PARENT-RUN on REAL weights: one process at a time, every bench
# through tools/realrun_lock.sh; ~50-75 min for the default grid at 32K (2 reps).
#
# What it does:
#   0. builds the real-text prompt file (README + docs/reports/*.md + src/core/model.cpp, unless
#      --prompt-file is given) -- the parent's E2 recipe, so numbers compare with SYNTHESIS §2;
#   1. one debug-level replay run (base flags, --replay-prompt tokens, default 8192):
#      tools/prefetch_vote_replay.py --budget on its layer events -> precision / recall, READS,
#      useful / wasted reads and est. GB per vote threshold, top-B and read budget, before any SSD
#      A/B (vote histograms do not depend on the flags; residency is the base run's);
#   2. one uncounted warm-up run (base flags; --no-warmup skips it) so rep 1's first run does not
#      alone pay the cold dense.bin / page-cache state; then the grid, INTERLEAVED: rep 1 runs every
#      variant in order (each reference first), then rep 2, ... so drift (thermal, page cache,
#      other load) hits base and variants alike. Info level,
#      cold arena (--no-arena-warm: comparable runs, the user's snapshot untouched). Variants:
#        base       current defaults                        v2 / v3     --prefetch-vote 2 / 3
#        tb32/tb64  --prefetch-top-b 32 / 64                bud16/32/64 --prefetch-budget 16 / 32 / 64
#        bud512     --prefetch-budget 512 (vote ORDER only: the budget never binds at ~34 reads/layer)
#        v2bud32    --prefetch-vote 2 --prefetch-budget 32  nodemote    --demote-unused-prefetch off
#        auto       --spec auto (reference of auto_kv)      auto_kv     --spec auto --mtp-append kv
#        c128       --chunk 128 (reference of c128v3)       c128v3      --chunk 128 --prefetch-vote 3
#      (--mtp-append only acts under --spec auto / mtp, hence the auto pair. c128* change the chunk,
#      so their generated ids are compared with c128, and c128 itself is reported against base.)
#   3. a table (OUT/summary.txt): prefill tok/s per rep, paired per-rep ratio to the reference,
#      prefill-phase IO (misses, prefetch issued / wasted / over-budget, GB read), first 8 generated
#      ids == reference, and the verdict: KEEP if every rep's prefill tok/s >= 1.08 x the same rep's
#      reference and the ids equal (auto_kv: KEEP at >= 1.01, FLIP-OK at >= 0.99 since its rows are
#      bitwise the same; c128 is informational vs base).
#
# Weights are never opened by this script: it only checks that the files exist and refuses to run
# otherwise. --dry-run prints every command (no weights or binary needed).
#
# usage: tools/prefetch_budget_ab.sh [options] [-- extra nemo bench args]
#   --weights-dir DIR   (default <repo>/weights, else ~/nemo-engine/weights)
#   --nemo PATH         (default <repo>/build/nemo)     --backend metal|cpu (default metal)
#   --prompt N          grid prompt tokens (default 32768)   --replay-prompt N (default 8192; 0 = skip)
#   --prompt-file F     real text (default: generated, see 0.; "none" = the built-in synthetic prompt)
#   --tokens N          (default 8)                     --ctx N (default 65536)
#   --arena-mb N        (default 22528 = the live auto value)
#   --reps N            (default 2)                     --variants a,b,..  (default: all of 2.)
#   --out DIR           (default <repo>/build/prefetch_budget_ab)
#   --no-warmup         skip the uncounted warm-up run
#   --no-lock           skip tools/realrun_lock.sh (SYNTHETIC weights only)
#   --dry-run           print the plan + commands, run nothing
set -o pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NEMO="$ROOT/build/nemo"; W=""; BACKEND=metal; OUT="$ROOT/build/prefetch_budget_ab"
PROMPT=32768; REPLAY=8192; PFILE=""; TOKENS=8; CTX=65536; ARENA=22528; REPS=2; VARIANTS=""; LOCK=1; DRY=0; WARM=1
EXTRA=()
die() { echo "prefetch_budget_ab: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --weights-dir) W="$2"; shift ;;
    --nemo) NEMO="$2"; shift ;;
    --backend) BACKEND="$2"; shift ;;
    --prompt) PROMPT="$2"; shift ;;
    --replay-prompt) REPLAY="$2"; shift ;;
    --prompt-file) PFILE="$2"; shift ;;
    --tokens) TOKENS="$2"; shift ;;
    --ctx) CTX="$2"; shift ;;
    --arena-mb) ARENA="$2"; shift ;;
    --reps) REPS="$2"; shift ;;
    --variants) VARIANTS="$2"; shift ;;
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
for v in "$PROMPT" "$REPLAY" "$TOKENS" "$CTX" "$ARENA" "$REPS"; do case "$v" in ''|*[!0-9]*) die "numeric options take integers" ;; esac; done
[ "$REPS" -ge 1 ] || die "--reps must be >= 1"
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac

ALL="base v2 v3 tb32 tb64 bud16 bud32 bud64 bud512 v2bud32 nodemote auto auto_kv c128 c128v3"
[ -n "$VARIANTS" ] || VARIANTS="$ALL"
VARIANTS="${VARIANTS//,/ }"
flags_of() {
  case "$1" in
    base) echo "" ;;
    v2) echo "--prefetch-vote 2" ;;
    v3) echo "--prefetch-vote 3" ;;
    tb32) echo "--prefetch-top-b 32" ;;
    tb64) echo "--prefetch-top-b 64" ;;
    bud16) echo "--prefetch-budget 16" ;;
    bud32) echo "--prefetch-budget 32" ;;
    bud64) echo "--prefetch-budget 64" ;;
    bud512) echo "--prefetch-budget 512" ;;
    v2bud32) echo "--prefetch-vote 2 --prefetch-budget 32" ;;
    nodemote) echo "--demote-unused-prefetch off" ;;
    auto) echo "--spec auto" ;;
    auto_kv) echo "--spec auto --mtp-append kv" ;;
    c128) echo "--chunk 128" ;;
    c128v3) echo "--chunk 128 --prefetch-vote 3" ;;
    *) return 1 ;;
  esac
}
for v in $VARIANTS; do flags_of "$v" >/dev/null || die "unknown variant '$v' (known: $ALL)"; done
# the reference of each variant must run too (and first within a rep)
ref_of() { case "$1" in base|auto|c128) echo "$1" ;; auto_kv) echo auto ;; c128v3) echo c128 ;; *) echo base ;; esac; }
ORDERED=""
for v in $VARIANTS; do
  r="$(ref_of "$v")"
  case " $ORDERED " in *" $r "*) ;; *) ORDERED="$ORDERED $r" ;; esac
  case " $ORDERED " in *" $v "*) ;; *) ORDERED="$ORDERED $v" ;; esac
done
case " $ORDERED " in *" base "*) ;; *) ORDERED="base$ORDERED" ;; esac   # ids are always checked against base
ORDERED="${ORDERED# }"

[ -n "$PFILE" ] || PFILE="$OUT/real_prompt.txt"
LOCKCMD=()
[ "$LOCK" = 1 ] && LOCKCMD=("$ROOT/tools/realrun_lock.sh")
bench_cmd() {   # name rep prompt level extra-flags...
  local name="$1" rep="$2" np="$3" lvl="$4"; shift 4
  local pf=()
  [ "$PFILE" = none ] || pf=(--prompt-file "$PFILE")
  echo "${LOCKCMD[*]} $NEMO bench --weights-dir $W --backend $BACKEND ${pf[*]} --prompt $np --tokens $TOKENS --temp 0" \
       "--mtp off --ctx $CTX --arena-mb $ARENA --no-arena-warm --log-level $lvl --log-file $OUT/$name.$rep.jsonl" \
       "--summary-file $OUT/$name.$rep.json $* ${EXTRA[*]}"
}
REPLAY_ARGS="--votes 1,2,3,4,6,8 --top-b 32,64,96,128 --budget 8,16,32,64,96"

echo "prefetch_budget_ab: weights $W, backend $BACKEND, prompt $PROMPT (replay $REPLAY), ctx $CTX, arena $ARENA MiB, reps $REPS"
echo "  run order per rep (interleaved): $ORDERED"
echo "  prompt file: $PFILE   out: $OUT   lock: $([ "$LOCK" = 1 ] && echo tools/realrun_lock.sh || echo none)"
if [ "$DRY" = 1 ]; then
  [ "$REPLAY" -gt 0 ] && { bench_cmd replay 0 "$REPLAY" debug --kernel-events off;
                           echo "python3 -I $ROOT/tools/prefetch_vote_replay.py $OUT/replay.0.jsonl $REPLAY_ARGS"; }
  [ "$WARM" = 1 ] && bench_cmd warmup 0 "$PROMPT" info
  for r in $(seq 1 "$REPS"); do for v in $ORDERED; do bench_cmd "$v" "$r" "$PROMPT" info $(flags_of "$v"); done; done
  exit 0
fi

# refuse unless the weights exist (existence only; never opened here)
for f in params.json manifest.json dense.bin experts.bin tekken.json; do
  [ -e "$W/$f" ] || die "weights missing: $W/$f (nothing run)"
done
[ -x "$NEMO" ] || die "no nemo binary at $NEMO (make -f tests/diag.mk nemo)"
mkdir -p "$OUT" || die "cannot create $OUT"
if [ "$PFILE" = "$OUT/real_prompt.txt" ] && [ ! -s "$PFILE" ]; then
  { cat "$ROOT/README.md"; for f in "$ROOT"/docs/reports/*.md; do printf '\n\n---\n\n'; cat "$f"; done
    printf '\n\n---\n\n'; cat "$ROOT/src/core/model.cpp"; } > "$PFILE" || die "cannot write $PFILE"
fi

run() { echo "+ $*"; eval "$*"; }
if [ "$REPLAY" -gt 0 ]; then
  run "$(bench_cmd replay 0 "$REPLAY" debug --kernel-events off)" > "$OUT/replay.0.out" 2>&1 || die "replay run failed (see $OUT/replay.0.out)"
  # shellcheck disable=SC2086
  python3 -I "$ROOT/tools/prefetch_vote_replay.py" "$OUT/replay.0.jsonl" $REPLAY_ARGS | tee "$OUT/replay.txt"
fi
FAILED=0
if [ "$WARM" = 1 ]; then
  run "$(bench_cmd warmup 0 "$PROMPT" info)" > "$OUT/warmup.0.out" 2>&1 || echo "  warm-up run FAILED (see $OUT/warmup.0.out)"
fi
for r in $(seq 1 "$REPS"); do
  for v in $ORDERED; do
    run "$(bench_cmd "$v" "$r" "$PROMPT" info $(flags_of "$v"))" > "$OUT/$v.$r.out" 2>&1 || { echo "  $v rep $r FAILED (see $OUT/$v.$r.out)"; FAILED=1; }
  done
done

python3 -I - "$OUT" "$REPS" $ORDERED <<'EOF' | tee "$OUT/summary.txt"
import json, os, sys
out, reps, variants = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
def load(v, r):
    try:
        s = json.load(open(os.path.join(out, f"{v}.{r}.json")))
    except (OSError, ValueError):
        return None
    pre, ids = {}, []
    try:
        for line in open(os.path.join(out, f"{v}.{r}.jsonl"), encoding="utf-8"):
            e = json.loads(line)
            if e.get("ev") == "phase" and e.get("name") == "prefill":
                pre = e.get("arena", {})
            elif e.get("ev") == "token":
                ids += e.get("ids", [])
    except (OSError, ValueError):
        pass
    return {"tok_s": s.get("prefill_tok_s", 0.0), "decode": s.get("decode_tok_s", 0.0), "pre": pre, "ids": ids[:8]}
res = {v: [load(v, r) for r in range(1, reps + 1)] for v in variants}
REF = {"auto_kv": "auto", "c128v3": "c128"}
ref_of = lambda v: v if v in ("base", "auto") else ("base" if v == "c128" else REF.get(v, "base"))
print(f"{'variant':<9} {'ref':<5} {'prefill tok/s (reps)':<22} {'x ref/rep':<16} {'misses':>8} {'pf issued':>10} "
      f"{'pf wasted':>10} {'over-bud':>9} {'GB read':>8} {'ids==ref':>8}  verdict")
for v in variants:
    rs = res[v]
    if not any(rs):
        print(f"{v:<9} (no result)"); continue
    rv = ref_of(v)
    ref = res.get(rv, [])
    ratios = [(x["tok_s"] / y["tok_s"]) if (x and y and y["tok_s"]) else 0.0 for x, y in zip(rs, ref)]
    ids_ref = "c128" if v == "c128v3" else ("auto" if v == "auto_kv" else "base")
    r0 = [x for x in res.get(ids_ref, []) if x]
    ok_rs = [x for x in rs if x]
    ids_ok = bool(r0) and all(x["ids"] == r0[0]["ids"] for x in ok_rs) and len(ok_rs) == reps
    p = ok_rs[0]["pre"]
    if v in ("base", "auto"):
        verdict = "ref"
    elif v == "c128":
        verdict = "info (ref of c128v3)"
    elif v == "auto_kv":
        verdict = ("KEEP" if min(ratios) >= 1.01 else "FLIP-OK" if min(ratios) >= 0.99 else "drop") if ids_ok else "IDS DIFFER"
    else:
        verdict = ("KEEP" if min(ratios) >= 1.08 else "drop") if ids_ok else "IDS DIFFER"
    reps_s = " / ".join("%.1f" % x["tok_s"] if x else "-" for x in rs)
    rat_s = " / ".join("%.3f" % q for q in ratios)
    print(f"{v:<9} {rv:<5} {reps_s:<22} {rat_s:<16} {p.get('misses', 0):>8} {p.get('prefetch_issued', 0):>10} "
          f"{p.get('prefetch_wasted', 0):>10} {p.get('prefetch_over_budget', 0):>9} {p.get('bytes_read', 0) / 1e9:>8.2f} "
          f"{str(ids_ok):>8}  {verdict}")
print("rule: KEEP if every rep's prefill tok/s >= 1.08 x the same rep's reference and the first 8 ids equal;")
print("      auto_kv (bitwise rows): KEEP >= 1.01, FLIP-OK >= 0.99. Decode p50 must not regress > 2% (see the .json).")
print("      'IDS DIFFER' blocks everything: IO scheduling must never change tokens (file a bug).")
EOF
exit $FAILED
