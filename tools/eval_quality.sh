#!/usr/bin/env bash
# eval_quality.sh -- real-weight quality evaluation through `nemo eval` (GitHub issue #1, REPORT-eval.md).
#
# Runs (each nemo process through tools/realrun_lock.sh: one real-weight run at a time on this Mac):
#   ppl      nemo eval --corpus tools/eval_data/corpus_en.txt --ctx-len 2048 --backend metal
#   mcq      (--mcq) nemo eval --mcq tools/eval_data/mcq_sample.jsonl
#   variants (--compare = --variant bf16="--dense bf16"; --variant NAME="FLAGS" for others, e.g. later
#            --variant dense4="--dense4"): the same runs with those flags, then a delta table vs the base
#            run (the engine defaults: int8 dense + int8 lm head).
# Every run: --json, --log-level info, --log-file / --summary-file under the result dir, and a
# worktree-local arena warm-start snapshot (build/eval-runs/arena-warm.bin; never ~/.cache's).
# Results: <out>/{ppl,mcq}_<variant>.json (exit summary: metrics + config), .jsonl (event log with
# per-window / per-item events), .out (stdout), .err (stderr); the table on stdout.
#
# Regression gate: --gate REL fails (exit 3) when the base run's mean NLL is more than REL (relative)
# above the reference: a stored summary (--baseline FILE, e.g. an earlier run's ppl_base.json) and/or
# the bf16 run of --compare. Without --gate the deltas are only reported.
#
# Corpus attribution: tools/eval_data/corpus_en.txt is the Preamble and Article I of the Constitution
# of the United States (1787; public domain), verbatim from the National Archives transcription
# https://www.archives.gov/founding-docs/constitution-transcript (spelling and punctuation of the
# original parchment). tools/eval_data/mcq_sample.jsonl: 12 hand-written general-knowledge questions.
# Own data: tools/eval_data/README.md (formats).
#
# usage: tools/eval_quality.sh [options] [-- extra nemo flags for every run]
#   --weights-dir DIR    checkpoint (default $NEMO_WEIGHTS_DIR, else ~/nemo-engine/weights)
#   --backend metal|cpu  (default metal)
#   --ctx-len N          perplexity window, BOS included (default 2048)
#   --stride N           sliding windows (default: disjoint)
#   --corpus FILE        (default tools/eval_data/corpus_en.txt)
#   --no-ppl             skip the perplexity run(s)
#   --mcq [FILE]         also run multiple choice (default file tools/eval_data/mcq_sample.jsonl)
#   --compare            also run --dense bf16 (int8 vs bf16 dense delta table)
#   --variant NAME=FLAGS another run with FLAGS (repeatable; NAME: letters, digits, _ -)
#   --base FLAGS         flags of the base run (default none: the engine defaults)
#   --baseline FILE      reference summary JSON for the base ppl run (same corpus / ctx-len / stride)
#   --gate REL           exit 3 when base mean NLL > reference * (1 + REL)
#   --out DIR            result dir (default build/eval-runs/<YYYYmmdd-HHMMSS>)
#   --arena-file PATH    arena warm-start snapshot (default build/eval-runs/arena-warm.bin)
#   --nemo PATH          binary (default build/nemo; built with make -f tests/diag.mk nemo if missing)
#   --no-lock            skip tools/realrun_lock.sh (synthetic models / tests only)
#   --dry-run            print the commands, run nothing (still refuses, exit 2, if the weights are missing)
# exit: 0 ok | 1 a run failed | 2 usage / weights missing | 3 gate failed | 4 baseline not comparable
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEIGHTS="${NEMO_WEIGHTS_DIR:-$HOME/nemo-engine/weights}"
BACKEND=metal
CTX_LEN=2048
STRIDE=
CORPUS="$ROOT/tools/eval_data/corpus_en.txt"
MCQ=
DO_PPL=1
BASELINE=
GATE=
OUT=
ARENA="$ROOT/build/eval-runs/arena-warm.bin"
NEMO="$ROOT/build/nemo"
LOCK=1
DRY=0
VARIANTS=("base=")
EXTRA=()

die() { echo "eval_quality: $*" >&2; exit 2; }

while [ $# -gt 0 ]; do
  case "$1" in
    --weights-dir) WEIGHTS="${2:?--weights-dir needs a value}"; shift 2 ;;
    --backend) BACKEND="${2:?}"; shift 2 ;;
    --ctx-len) CTX_LEN="${2:?}"; shift 2 ;;
    --stride) STRIDE="${2:?}"; shift 2 ;;
    --corpus) CORPUS="${2:?}"; shift 2 ;;
    --no-ppl) DO_PPL=0; shift ;;
    --mcq)
      if [ $# -ge 2 ] && [ "${2#--}" = "$2" ]; then MCQ="$2"; shift 2
      else MCQ="$ROOT/tools/eval_data/mcq_sample.jsonl"; shift; fi ;;
    --compare) VARIANTS+=("bf16=--dense bf16"); shift ;;
    --variant)
      v="${2:?--variant needs NAME=FLAGS}"
      n="${v%%=*}"
      [ "$n" != "$v" ] && [ -n "$n" ] && [ "${n//[A-Za-z0-9_-]/}" = "" ] && [ "$n" != base ] || die "bad --variant '$v' (NAME=FLAGS)"
      VARIANTS+=("$v"); shift 2 ;;
    --base) VARIANTS[0]="base=${2?}"; shift 2 ;;
    --baseline) BASELINE="${2:?}"; shift 2 ;;
    --gate) GATE="${2:?}"; shift 2 ;;
    --out) OUT="${2:?}"; shift 2 ;;
    --arena-file) ARENA="${2:?}"; shift 2 ;;
    --nemo) NEMO="${2:?}"; shift 2 ;;
    --no-lock) LOCK=0; shift ;;
    --dry-run) DRY=1; shift ;;
    --) shift; EXTRA=("$@"); break ;;
    -h|--help) sed -n '2,/^set -uo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown option '$1' (--help)" ;;
  esac
done

[ "$BACKEND" = metal ] || [ "$BACKEND" = cpu ] || die "--backend must be metal or cpu"
case "$CTX_LEN" in ''|*[!0-9]*) die "--ctx-len must be a positive integer" ;; esac
[ -z "$STRIDE" ] || case "$STRIDE" in *[!0-9]*) die "--stride must be a positive integer" ;; esac
[ -z "$GATE" ] || python3 -I -c 'import sys; v = float(sys.argv[1]); sys.exit(0 if v >= 0 else 1)' "$GATE" 2>/dev/null ||
  die "--gate must be a number >= 0 (relative mean-NLL rise, e.g. 0.005)"
[ "$DO_PPL" = 1 ] || [ -n "$MCQ" ] || die "nothing to run (--no-ppl without --mcq)"
[ "$DO_PPL" = 1 ] || [ -z "$BASELINE" ] || die "--baseline compares a perplexity run (drop --no-ppl)"
[ "$DO_PPL" = 0 ] || [ -f "$CORPUS" ] || die "corpus not found: $CORPUS"
[ -z "$MCQ" ] || [ -f "$MCQ" ] || die "mcq file not found: $MCQ"
[ -z "$BASELINE" ] || [ -f "$BASELINE" ] || die "baseline not found: $BASELINE"
[ -n "$OUT" ] || OUT="$ROOT/build/eval-runs/$(date '+%Y%m%d-%H%M%S')"

# Existence checks only: this script never opens the checkpoint files itself.
weights_ok() {
  local f
  [ -d "$WEIGHTS" ] || return 1
  for f in manifest.json params.json tekken.json dense.bin experts.bin; do [ -f "$WEIGHTS/$f" ] || return 1; done
}

PREFIX=()
[ "$LOCK" = 1 ] && PREFIX=("$ROOT/tools/realrun_lock.sh")

# cmd_for MODE VARIANT-FLAGS -> CMD (array)
cmd_for() {
  local mode="$1" vflags="$2" name="$3"
  CMD=(${PREFIX[@]+"${PREFIX[@]}"} "$NEMO" eval --weights-dir "$WEIGHTS" --backend "$BACKEND")
  if [ "$mode" = ppl ]; then
    CMD+=(--corpus "$CORPUS" --ctx-len "$CTX_LEN")
    [ -z "$STRIDE" ] || CMD+=(--stride "$STRIDE")
  else
    CMD+=(--mcq "$MCQ")
  fi
  CMD+=(--json --log-level info --log-file "$OUT/${mode}_${name}.jsonl" --summary-file "$OUT/${mode}_${name}.json"
        --arena-warm-file "$ARENA")
  # shellcheck disable=SC2206  # variant flags split on whitespace by design
  [ -z "$vflags" ] || CMD+=($vflags)
  [ ${#EXTRA[@]} -eq 0 ] || CMD+=("${EXTRA[@]}")
}

MODES=()
[ "$DO_PPL" = 1 ] && MODES+=(ppl)
[ -n "$MCQ" ] && MODES+=(mcq)

if [ "$DRY" = 1 ]; then
  echo "# eval_quality dry run: weights $WEIGHTS ($(weights_ok && echo present || echo MISSING)), results -> $OUT"
  [ -x "$NEMO" ] || echo "make -f $ROOT/tests/diag.mk nemo"
  for v in "${VARIANTS[@]}"; do
    for mode in "${MODES[@]}"; do
      cmd_for "$mode" "${v#*=}" "${v%%=*}"
      printf '%q ' "${CMD[@]}"; echo
    done
  done
  weights_ok || { echo "eval_quality: refusing: weights missing at $WEIGHTS (need manifest.json params.json tekken.json dense.bin experts.bin)" >&2; exit 2; }
  exit 0
fi

weights_ok || die "refusing: weights missing at $WEIGHTS (need manifest.json params.json tekken.json dense.bin experts.bin)"
if [ ! -x "$NEMO" ]; then
  echo "eval_quality: building $NEMO" >&2
  make -s -f "$ROOT/tests/diag.mk" nemo || exit 1
fi
mkdir -p "$OUT" "$(dirname "$ARENA")" || exit 1

failed=0
for v in "${VARIANTS[@]}"; do
  name="${v%%=*}"
  for mode in "${MODES[@]}"; do
    cmd_for "$mode" "${v#*=}" "$name"
    printf '%q ' "${CMD[@]}" > "$OUT/${mode}_${name}.cmd"; echo >> "$OUT/${mode}_${name}.cmd"
    echo "eval_quality: $mode $name ..." >&2
    t0=$(date +%s)
    "${CMD[@]}" > "$OUT/${mode}_${name}.out" 2> "$OUT/${mode}_${name}.err"
    rc=$?
    echo "eval_quality: $mode $name rc $rc ($(( $(date +%s) - t0 )) s)" >&2
    [ "$rc" = 0 ] || { failed=1; tail -3 "$OUT/${mode}_${name}.err" >&2; }
  done
done

names=()
for v in "${VARIANTS[@]}"; do names+=("${v%%=*}"); done
python3 -I - "$OUT" "${BASELINE:-}" "${GATE:-}" "${names[@]}" <<'PY'
import json, math, os, sys
out, baseline, gate, names = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
gate = float(gate) if gate else None

def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None

def f(v, fmt):
    return format(v, fmt) if isinstance(v, (int, float)) and math.isfinite(v) else "-"

def rel(a, b):
    return (a - b) / b if isinstance(a, (int, float)) and isinstance(b, (int, float)) and b else None

code = 0
ppl = {n: load(os.path.join(out, f"ppl_{n}.json")) for n in names}
mcq = {n: load(os.path.join(out, f"mcq_{n}.json")) for n in names}
base = ppl.get("base")
if any(ppl.values()):
    s0 = next(s for s in ppl.values() if s)
    print(f"\nperplexity: {s0.get('corpus')} | {s0.get('corpus_tokens')} tokens, {s0.get('corpus_bytes')} bytes | "
          f"ctx-len {s0.get('ctx_len')}, stride {s0.get('stride')} | backend {s0.get('backend')}")
    print(f"{'variant':<10} {'status':<11} {'ppl':>10} {'mean_nll':>10} {'bpb':>8} {'top1':>7} {'scored':>7} {'windows':>7} "
          f"{'tok/s':>7} {'load_s':>7} {'d_nll':>10} {'d_nll%':>8}  config")
    for n in names:
        s = ppl[n]
        if not s:
            print(f"{n:<10} {'missing':<11}")
            continue
        d = s.get("mean_nll") - base.get("mean_nll") if base and s.get("mean_nll") is not None and base.get("mean_nll") is not None else None
        r = rel(s.get("mean_nll"), base.get("mean_nll")) if base else None
        c = s.get("config", {})
        print(f"{n:<10} {s.get('status', '?'):<11} {f(s.get('ppl'), '.4f'):>10} {f(s.get('mean_nll'), '.5f'):>10} "
              f"{f(s.get('bpb'), '.4f'):>8} {f(s.get('top1_acc'), '.4f'):>7} {s.get('tokens_scored', '-'):>7} {s.get('windows', '-'):>7} "
              f"{f(s.get('tok_s'), '.1f'):>7} {f((s.get('load_ms') or 0) / 1e3, '.1f'):>7} {f(d, '+.5f'):>10} "
              f"{f(r * 100 if r is not None else None, '+.3f'):>8}  dense={c.get('dense')} skip={c.get('dense_skip')} "
              f"lm_head={c.get('lm_head')} mma={c.get('mma_dense')}")
if any(mcq.values()):
    m0 = next(s for s in mcq.values() if s)
    mb = mcq.get("base")
    print(f"\nmultiple choice: {m0.get('mcq')} | {m0.get('items')} items, {m0.get('format')}, {m0.get('n_shot')}-shot")
    print(f"{'variant':<10} {'status':<11} {'acc':>7} {'acc_norm':>8} {'correct':>7} {'ties':>5} {'nll_corr':>9} {'margin':>8} {'d_acc':>7} {'d_margin':>9}")
    for n in names:
        s = mcq[n]
        if not s:
            print(f"{n:<10} {'missing':<11}")
            continue
        da = s["accuracy"] - mb["accuracy"] if mb and s.get("accuracy") is not None and mb.get("accuracy") is not None else None
        dm = s["mean_margin"] - mb["mean_margin"] if mb and s.get("mean_margin") is not None and mb.get("mean_margin") is not None else None
        print(f"{n:<10} {s.get('status', '?'):<11} {f(s.get('accuracy'), '.4f'):>7} {f(s.get('accuracy_norm'), '.4f'):>8} "
              f"{str(s.get('correct', '-')) + '/' + str(s.get('items', '-')):>7} {s.get('ties', '-'):>5} {f(s.get('mean_nll_correct'), '.4f'):>9} "
              f"{f(s.get('mean_margin'), '+.4f'):>8} {f(da, '+.4f'):>7} {f(dm, '+.4f'):>9}")

# gate: the base ppl run vs the stored baseline and / or the bf16 run of --compare
refs = []
if baseline:
    b = load(baseline)
    keys = ("corpus_tokens", "corpus_bytes", "ctx_len", "stride", "tokens_scored")
    if not b or not base or any(b.get(k) != base.get(k) for k in keys):
        print(f"\ngate: baseline {baseline} is not comparable with this run "
              f"({ {k: (b or {}).get(k) for k in keys} } vs { {k: (base or {}).get(k) for k in keys} })")
        sys.exit(4)
    refs.append(("baseline " + os.path.basename(baseline), b))
if "bf16" in ppl and ppl["bf16"]:
    refs.append(("bf16 (--compare)", ppl["bf16"]))
for label, ref in refs:
    r = rel(base.get("mean_nll") if base else None, ref.get("mean_nll"))
    verdict = "-" if r is None else ("FAIL" if gate is not None and r > gate else ("ok" if gate is not None else "report only"))
    print(f"gate: base mean NLL vs {label}: {f(r * 100 if r is not None else None, '+.4f')}% "
          f"(limit {f(gate * 100 if gate is not None else None, '.4f')}%) -> {verdict}")
    if verdict == "FAIL" or (gate is not None and r is None):
        code = 3
sys.exit(code)
PY
gate_rc=$?
echo "eval_quality: results in $OUT" >&2
[ "$failed" = 0 ] || exit 1
exit "$gate_rc"
