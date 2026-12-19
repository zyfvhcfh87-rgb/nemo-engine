#!/bin/bash
# prefetch_width_ab.sh -- decode prefetch-width A/B on realistic decode (perf-verify-gate round).
#
# PARENT-RUN ONLY on real weights: every run goes through tools/realrun_lock.sh (one real-weight
# process machine-wide). Never run by worktree agents on weights/; verify the script itself
# with --dry-run, or end to end on a synthetic mini-model (build/diag_synth cpu DIR) with
# --backend cpu --no-lock (allowed only for a weights dir under this checkout's build/).
#
# Question: decode prefetch width 0 (default, top_k per token) vs 12 / 16 on real traffic, for
# --spec off and --spec auto (auto used to force width 0; an explicit --prefetch-width now
# applies). REPORT-arena §4.2: width 16 cut decode misses 24-38% on a frozen synthetic
# snapshot, but the round-6 real-prompt run saw prefetch churn (width 16: 55.6 tok/s vs 65.9
# with demote). Expected effect if it helps: -0.6 to -1.5 ms/token.
#
# Protocol: one warm-up run (spec off, width 0, 64 tokens, --arena-warm-save on) writes the
# worktree-local snapshot; every measurement run restores it frozen (--arena-warm-save off),
# so each starts from the same arena. Rounds interleave the widths (round r rotates the order)
# so drift / thermals spread over all arms. Matrix = specs x temps x widths x rounds.
#
# usage: tools/prefetch_width_ab.sh [options]
#   --dry-run              print the commands, run nothing (no binary / weights needed)
#   --bin PATH             nemo binary (default build/nemo; build: make -f tests/diag.mk nemo)
#   --weights-dir DIR      default $NEMO_WEIGHTS or ~/nemo-engine/weights (existence check only)
#   --backend metal|cpu    default metal
#   --prompt-file F        realistic prompt text (default tools/spec_prompt_code.txt; for the live
#                          regime use a long agent/code transcript, e.g. 8K-32K tokens)
#   --prompt N             prompt tokens kept from the file (default 2048; the file may be shorter)
#   --tokens N             decoded tokens per run (default 1024; matrix 512..2048)
#   --widths "0 12 16"     prefetch widths       --specs "off auto"   spec modes
#   --temps "1.0 0.7"      temperatures          --rounds 2           interleaved rounds
#   --seed S               sampling seed (default 1234; same for every arm)
#   --snap FILE            snapshot (default build/pw_snap.bin -- never the shared ~/.cache one)
#   --out DIR              results dir (default build/pw_ab)
#   --no-lock              synthetic verification only (weights dir must be under build/)
#   -- ARGS...             extra nemo flags for every run (e.g. --arena-mb 24576 --ctx 131072)
# Output: OUT/<label>.{json,jsonl,err} per run, OUT/results.tsv (one row per run) and the
# summary table + decision on stdout (also OUT/summary.txt).
#
# Decision rule (per spec mode; printed): adopt width W over 0 only if, at BOTH temperatures,
# the median decode tok/s improves >= 2% (or ms/token p50 drops >= 0.3 ms) AND every round
# agrees in sign AND decode misses/token falls; any arm whose p95 rises > 10% vetoes. Several
# qualifying widths: the smallest (least prefetch churn). Else keep 0.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DRY=0 NOLOCK=0
BIN="$ROOT/build/nemo"
W="${NEMO_WEIGHTS:-$HOME/nemo-engine/weights}"
BACKEND=metal
PFILE="$ROOT/tools/spec_prompt_code.txt"
PROMPT=2048 TOKENS=1024 ROUNDS=2 SEED=1234
WIDTHS="0 12 16" SPECS="off auto" TEMPS="1.0 0.7"
SNAP="$ROOT/build/pw_snap.bin"
OUT="$ROOT/build/pw_ab"
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --no-lock) NOLOCK=1 ;;
    --bin) BIN=$2; shift ;;
    --weights-dir) W=$2; shift ;;
    --backend) BACKEND=$2; shift ;;
    --prompt-file) PFILE=$2; shift ;;
    --prompt) PROMPT=$2; shift ;;
    --tokens) TOKENS=$2; shift ;;
    --widths) WIDTHS=$2; shift ;;
    --specs) SPECS=$2; shift ;;
    --temps) TEMPS=$2; shift ;;
    --rounds) ROUNDS=$2; shift ;;
    --seed) SEED=$2; shift ;;
    --snap) SNAP=$2; shift ;;
    --out) OUT=$2; shift ;;
    --) shift; EXTRA=("$@"); break ;;
    -h|--help) sed -n '2,46p' "$0"; exit 0 ;;
    *) echo "prefetch_width_ab: unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done

# ---- preflight (existence checks only: nothing under the weights dir is opened here) ----
fail() { echo "prefetch_width_ab: $*" >&2; exit 2; }
case "$BACKEND" in metal|cpu) ;; *) fail "--backend must be metal or cpu" ;; esac
[ -f "$PFILE" ] || fail "prompt file not found: $PFILE"
for v in $WIDTHS; do [[ "$v" =~ ^[0-9]+$ ]] || fail "bad width $v"; done
for v in $SPECS; do case "$v" in off|auto|mtp|lookup) ;; *) fail "bad spec $v" ;; esac; done
[[ "$ROUNDS" =~ ^[1-9][0-9]*$ ]] || fail "--rounds must be >= 1"
WABS="$(cd "$W" 2>/dev/null && pwd || echo "$W")"
if [ "$NOLOCK" = 1 ]; then
  case "$WABS/" in "$ROOT/build/"*) ;; *) fail "--no-lock is for synthetic weights under $ROOT/build/ only" ;; esac
fi
if [ "$DRY" = 0 ]; then
  [ -x "$BIN" ] || fail "binary not found: $BIN (make -f tests/diag.mk nemo)"
  [ -e "$W/params.json" ] && [ -e "$W/manifest.json" ] || fail "weights missing under $W (refusing to run)"
  command -v python3 >/dev/null || fail "python3 needed for the summary"
fi
mkdir -p "$OUT" "$(dirname "$SNAP")"

LOCK=("$ROOT/tools/realrun_lock.sh")
[ "$NOLOCK" = 1 ] && LOCK=()
COMMON=(--weights-dir "$W" --backend "$BACKEND" --prompt-file "$PFILE" --prompt "$PROMPT"
        --seed "$SEED" --arena-warm-file "$SNAP" --log-level info --kernel-events off)

run_one() {   # label, then nemo bench args
  local label=$1; shift
  local cmd=(${LOCK[@]+"${LOCK[@]}"} "$BIN" bench "${COMMON[@]}" "$@" ${EXTRA[@]+"${EXTRA[@]}"} --log-file "$OUT/$label.jsonl")
  if [ "$DRY" = 1 ]; then
    printf '%q ' "${cmd[@]}"; printf '> %q 2> %q\n' "$OUT/$label.json" "$OUT/$label.err"
    return 0
  fi
  rm -f "$OUT/$label.jsonl"
  "${cmd[@]}" < /dev/null > "$OUT/$label.json" 2> "$OUT/$label.err"
  local rc=$?
  if [ $rc -ne 0 ]; then echo "  $label: rc=$rc ($(tail -1 "$OUT/$label.err"))" >&2; return $rc; fi
  echo "  $label done"
}

echo "== prefetch width A/B: widths [$WIDTHS] specs [$SPECS] temps [$TEMPS] rounds $ROUNDS, prompt $PROMPT tok of" \
     "$(basename "$PFILE"), $TOKENS decode tokens, backend $BACKEND, snapshot $SNAP"
echo "== warm-up (writes the snapshot)"
run_one warmup --spec off --prefetch-width 0 --temp 1.0 --tokens 64 --arena-warm-save on || exit 1
labels=()
for ((r = 1; r <= ROUNDS; r++)); do
  # rotate the width order each round (interleaving): r1 0 12 16, r2 12 16 0, r3 16 0 12, ...
  ws=($WIDTHS)
  k=$(( (r - 1) % ${#ws[@]} ))
  order=("${ws[@]:$k}" "${ws[@]:0:$k}")
  echo "== round $r (width order ${order[*]})"
  for spec in $SPECS; do
    for temp in $TEMPS; do
      for w in "${order[@]}"; do
        label="r${r}_${spec}_t${temp}_w${w}"
        run_one "$label" --spec "$spec" --prefetch-width "$w" --temp "$temp" --tokens "$TOKENS" --arena-warm-save off || exit 1
        labels+=("$label")
      done
    done
  done
done
[ "$DRY" = 1 ] && { echo "(dry run: nothing executed)"; exit 0; }

python3 -I - "$OUT" "$WIDTHS" "${labels[@]}" <<'EOF' | tee "$OUT/summary.txt"
import json, os, statistics, sys
out, widths, labels = sys.argv[1], [int(w) for w in sys.argv[2].split()], sys.argv[3:]
rows = []
for lb in labels:
    with open(os.path.join(out, lb + ".json")) as f:
        lines = [l for l in f.read().splitlines() if l.strip()]
    d = json.loads(lines[-1])
    dec = dict(misses=0, pf_issued=0, pf_hits=0, wasted=0, wait_us=0, read_bytes=0, evict=0)
    emitted = steps = 0
    with open(os.path.join(out, lb + ".jsonl")) as f:
        for line in f:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("ev") != "token" or e.get("phase") != "decode":
                continue
            a = e.get("arena") or {}
            for k in dec:
                dec[k] += a.get(k, 0)
            emitted += e.get("emitted", 1)
            steps += 1
    r, spec, temp, w = lb.split("_")
    tok = max(emitted, 1)
    au = (d.get("mtp") or {}).get("auto") or {}
    rows.append(dict(label=lb, round=int(r[1:]), spec=spec, temp=temp[1:], width=int(w[1:]), tok_s=d["decode_tok_s"],
                     p50=d["ms_per_token"]["p50"], p95=d["ms_per_token"]["p95"], step_p50=d["ms_per_step"]["p50"],
                     miss_tok=dec["misses"] / tok, wasted_tok=dec["wasted"] / tok, pf_tok=dec["pf_issued"] / tok,
                     pf_hit=(dec["pf_hits"] / dec["pf_issued"]) if dec["pf_issued"] else 0.0,
                     wait_ms_tok=dec["wait_us"] / tok / 1e3, mb_tok=dec["read_bytes"] / tok / 1e6, tokens=emitted, steps=steps,
                     mtp_steps=au.get("mtp_steps", 0), plain_steps=au.get("plain_steps", 0), status=d.get("status", "?")))
cols = ["label", "round", "spec", "temp", "width", "tok_s", "p50", "p95", "step_p50", "miss_tok", "wasted_tok", "pf_tok",
        "pf_hit", "wait_ms_tok", "mb_tok", "tokens", "steps", "mtp_steps", "plain_steps", "status"]
with open(os.path.join(out, "results.tsv"), "w") as f:
    f.write("\t".join(cols) + "\n")
    for x in rows:
        f.write("\t".join(("%.4g" % x[c]) if isinstance(x[c], float) else str(x[c]) for c in cols) + "\n")
med = lambda xs: statistics.median(xs) if xs else float("nan")
print("%-5s %-4s %5s | %8s %7s %7s | %8s %9s %7s %7s %8s | %s" % ("spec", "temp", "width", "tok/s", "p50", "p95", "miss/tok",
      "waste/tok", "pf/tok", "pf_hit", "wait/tok", "vs width 0"))
verdict = {}
for spec in dict.fromkeys(x["spec"] for x in rows):
    ok_by_w = {w: True for w in widths if w != 0}
    for temp in dict.fromkeys(x["temp"] for x in rows if x["spec"] == spec):
        arm = lambda w: [x for x in rows if x["spec"] == spec and x["temp"] == temp and x["width"] == w]
        base = arm(0)
        b_tok, b_p50, b_p95, b_miss = (med([x[k] for x in base]) for k in ("tok_s", "p50", "p95", "miss_tok"))
        for w in widths:
            a = arm(w)
            t, p50, p95, miss = (med([x[k] for x in a]) for k in ("tok_s", "p50", "p95", "miss_tok"))
            rel = ""
            if w != 0 and base:
                dt = 100.0 * (t - b_tok) / b_tok
                rel = "tok/s %+5.1f%%  p50 %+5.2f ms  miss/tok %+5.1f%%" % (dt, p50 - b_p50,
                      100.0 * (miss - b_miss) / b_miss if b_miss else 0.0)
                rounds = sorted(set(x["round"] for x in a))
                signs = []
                for rr in rounds:
                    ta = [x["tok_s"] for x in a if x["round"] == rr]
                    tb = [x["tok_s"] for x in base if x["round"] == rr]
                    if ta and tb:
                        signs.append(ta[0] > tb[0])
                good = (dt >= 2.0 or (b_p50 - p50) >= 0.3) and all(signs) and miss < b_miss and p95 <= 1.10 * b_p95
                ok_by_w[w] &= good
            print("%-5s %-4s %5d | %8.2f %7.2f %7.2f | %8.1f %9.1f %7.1f %7.2f %8.2f | %s" % (spec, temp, w, t, p50, p95,
                  miss, med([x["wasted_tok"] for x in a]), med([x["pf_tok"] for x in a]), med([x["pf_hit"] for x in a]),
                  med([x["wait_ms_tok"] for x in a]), rel))
    best = [w for w, ok in ok_by_w.items() if ok]
    verdict[spec] = max(best, key=lambda w: -w) if best else 0
for spec, w in verdict.items():
    print("DECISION spec %-4s: prefetch width %d%s" % (spec, w, "" if w else " (keep the default; no arm met the rule)"))
EOF
