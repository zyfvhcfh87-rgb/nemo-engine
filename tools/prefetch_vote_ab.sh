#!/usr/bin/env bash
# prefetch_vote_ab.sh -- perf-prefetch-mtp round (docs/reports/REPORT-perf-prefetch-mtp.md §6):
# real-text prefill A/B of the selective lookahead prefetch (--prefetch-vote / --prefetch-top-b),
# the first-MoE cross-chunk prefetch (--prefetch-first-moe) and the cache-only MTP rows
# (--mtp-append kv). PARENT-RUN on REAL weights: one process at a time, every bench through
# tools/realrun_lock.sh; ~25-40 min for the default grid at 32K (2 reps).
#
# What it does:
#   0. builds the real-text prompt file (README + docs/reports/*.md + src/core/model.cpp, unless
#      --prompt-file is given) -- the parent's E2 recipe, so numbers compare with SYNTHESIS §2;
#   1. one debug-level replay run (base flags, --replay-prompt tokens, default 8192):
#      tools/prefetch_vote_replay.py on its layer events -> precision / recall per vote threshold
#      and top-B, before any SSD A/B (the vote histograms do not depend on the flags);
#   2. the grid: every variant x --reps at --prompt tokens (default 32768), info level, cold
#      arena (--no-arena-warm: comparable runs, the user's snapshot untouched). Variants:
#        base         current defaults                      v2      --prefetch-vote 2
#        v3           --prefetch-vote 3                     v2b96   --prefetch-vote 2 --prefetch-top-b 96
#        b64          --prefetch-top-b 64                   first   --prefetch-first-moe on
#        v2first      --prefetch-vote 2 --prefetch-first-moe on
#        auto_full    --spec auto --mtp-append full         auto_kv --spec auto --mtp-append kv
#      (auto_* run the AutoSession prompt path, i.e. one mtp_append per prefill chunk; top-B caps
#      prefetch TARGETS -- ~160-170 candidates per layer per 64-token chunk on real text, most of
#      them already resident -- not reads, so B well below ~64 approaches --no-prefetch);
#   3. a table (build/prefetch_vote_ab/summary.txt): prefill tok/s per rep, prefill-phase IO
#      (misses, prefetch issued / wasted, GB read), first 8 generated ids == base, and the decision
#      rule: KEEP a variant if both reps' prefill tok/s >= 1.08 x base (auto_kv: >= 1.01 x auto_full)
#      and its generated ids equal its reference's.
#
# Weights are never opened by this script: it only checks that the files exist and refuses to run
# otherwise. --dry-run prints every command (no weights or binary needed).
#
# usage: tools/prefetch_vote_ab.sh [options] [-- extra nemo bench args]
#   --weights-dir DIR   (default <repo>/weights, else ~/nemo-engine/weights)
#   --nemo PATH         (default <repo>/build/nemo)     --backend metal|cpu (default metal)
#   --prompt N          grid prompt tokens (default 32768)   --replay-prompt N (default 8192; 0 = skip)
#   --prompt-file F     real text (default: generated, see 0.)  --tokens N (default 8)
#   --ctx N             (default 65536)                 --arena-mb N (default 22528 = the live auto value)
#   --reps N            (default 2)                     --variants a,b,..  (default: all of 2.)
#   --out DIR           (default <repo>/build/prefetch_vote_ab)
#   --no-lock           skip tools/realrun_lock.sh (SYNTHETIC weights only)
#   --dry-run           print the plan + commands, run nothing
set -o pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NEMO="$ROOT/build/nemo"; W=""; BACKEND=metal; OUT="$ROOT/build/prefetch_vote_ab"
PROMPT=32768; REPLAY=8192; PFILE=""; TOKENS=8; CTX=65536; ARENA=22528; REPS=2; VARIANTS=""; LOCK=1; DRY=0
EXTRA=()
die() { echo "prefetch_vote_ab: $*" >&2; exit 2; }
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
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac

ALL="base v2 v3 v2b96 b64 first v2first auto_full auto_kv"
[ -n "$VARIANTS" ] || VARIANTS="$ALL"
VARIANTS="${VARIANTS//,/ }"
flags_of() {
  case "$1" in
    base) echo "" ;;
    v2) echo "--prefetch-vote 2" ;;
    v3) echo "--prefetch-vote 3" ;;
    v2b96) echo "--prefetch-vote 2 --prefetch-top-b 96" ;;
    b64) echo "--prefetch-top-b 64" ;;
    first) echo "--prefetch-first-moe on" ;;
    v2first) echo "--prefetch-vote 2 --prefetch-first-moe on" ;;
    auto_full) echo "--spec auto --mtp-append full" ;;
    auto_kv) echo "--spec auto --mtp-append kv" ;;
    *) return 1 ;;
  esac
}
for v in $VARIANTS; do flags_of "$v" >/dev/null || die "unknown variant '$v' (known: $ALL)"; done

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

echo "prefetch_vote_ab: weights $W, backend $BACKEND, prompt $PROMPT (replay $REPLAY), ctx $CTX, arena $ARENA MiB, reps $REPS"
echo "  variants: $VARIANTS"
echo "  prompt file: $PFILE   out: $OUT   lock: $([ "$LOCK" = 1 ] && echo tools/realrun_lock.sh || echo none)"
if [ "$DRY" = 1 ]; then
  [ "$REPLAY" -gt 0 ] && { bench_cmd replay 0 "$REPLAY" debug --kernel-events off;
                           echo "python3 -I $ROOT/tools/prefetch_vote_replay.py $OUT/replay.0.jsonl --votes 1,2,3,4,6,8 --top-b 32,64,96,128"; }
  for v in $VARIANTS; do for r in $(seq 1 "$REPS"); do bench_cmd "$v" "$r" "$PROMPT" info $(flags_of "$v"); done; done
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
  python3 -I "$ROOT/tools/prefetch_vote_replay.py" "$OUT/replay.0.jsonl" --votes 1,2,3,4,6,8 --top-b 32,64,96,128 \
    | tee "$OUT/replay.txt"
fi
FAILED=0
for v in $VARIANTS; do
  for r in $(seq 1 "$REPS"); do
    run "$(bench_cmd "$v" "$r" "$PROMPT" info $(flags_of "$v"))" > "$OUT/$v.$r.out" 2>&1 || { echo "  $v rep $r FAILED (see $OUT/$v.$r.out)"; FAILED=1; }
  done
done

python3 -I - "$OUT" "$REPS" $VARIANTS <<'EOF' | tee "$OUT/summary.txt"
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
ref_of = lambda v: "auto_full" if v == "auto_kv" else "base"
need = lambda v: 1.01 if v == "auto_kv" else 1.08
print(f"{'variant':<10} {'prefill tok/s (reps)':<24} {'x ref':>6} {'misses':>8} {'pf issued':>10} {'pf wasted':>10} "
      f"{'GB read':>8} {'ids==ref':>8}  verdict")
for v in variants:
    rs = [x for x in res[v] if x]
    if not rs:
        print(f"{v:<10} (no result)"); continue
    ref_v = v if v in ("base", "auto_full") else ref_of(v)
    ref = [x for x in res.get(ref_v, []) if x]
    base_t = sum(x["tok_s"] for x in ref) / len(ref) if ref else 0.0
    ratio = min(x["tok_s"] for x in rs) / base_t if base_t else 0.0
    base_ref = [x for x in res.get("base", []) if x]
    ids_ok = bool(base_ref) and all(x["ids"] == base_ref[0]["ids"] for x in rs)
    p = rs[0]["pre"]
    verdict = "ref" if v in ("base", "auto_full") else ("KEEP" if ratio >= need(v) and ids_ok else "drop")
    reps_s = " / ".join("%.1f" % x["tok_s"] for x in rs)
    print(f"{v:<10} {reps_s:<24} {ratio:>6.3f} {p.get('misses', 0):>8} "
          f"{p.get('prefetch_issued', 0):>10} {p.get('prefetch_wasted', 0):>10} {p.get('bytes_read', 0) / 1e9:>8.2f} "
          f"{str(ids_ok):>8}  {verdict}")
print("rule: KEEP if min-rep prefill tok/s >= 1.08 x base (auto_kv: >= 1.01 x auto_full) and the first 8 ids equal")
EOF
exit $FAILED
