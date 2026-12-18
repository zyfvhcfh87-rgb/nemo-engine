#!/bin/bash
# arena_bench.sh -- one locked real-weight bench + one-line arena summary.
# Usage: tools/arena_bench.sh <label> [--prompt P --tokens T] [extra nemo flags...]
#   defaults: --prompt 64 --tokens 64 --arena-mb 24576 --mtp off --backend metal
#   (later flags override earlier ones). Raw output: build/arena_runs/<label>.{json,jsonl,err}.
# Real-weight runs go through tools/realrun_lock.sh (one nemo process at a time machine-wide).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
W=${NEMO_WEIGHTS:-/Users/razvan-constantinbotezatu/nemo-engine/weights}
OUT="$ROOT/build/arena_runs"
mkdir -p "$OUT"
label="$1"; shift
"$ROOT/tools/realrun_lock.sh" "${NEMO_BIN:-$ROOT/build/nemo}" bench --weights-dir "$W" --backend metal --mtp off \
  --arena-mb 24576 --prompt 64 --tokens 64 --log-level info --kernel-events off \
  --log-file "$OUT/$label.jsonl" "$@" > "$OUT/$label.json" 2> "$OUT/$label.err"
rc=$?
if [ $rc -ne 0 ]; then echo "$label: rc=$rc"; tail -3 "$OUT/$label.err"; exit $rc; fi
python3 - "$OUT/$label.json" "$OUT/$label.jsonl" "$label" <<'EOF'
import json, sys
d = json.loads(open(sys.argv[1]).read().strip().splitlines()[-1])
dec = {"hits": 0, "misses": 0, "pf_issued": 0, "pf_hits": 0, "evict": 0, "read_bytes": 0, "wait_us": 0, "wait_pf_us": 0}
for line in open(sys.argv[2]):
    try: e = json.loads(line)
    except Exception: continue
    if e.get("ev") == "token":
        a = e.get("arena") or {}
        for k in dec: dec[k] += a.get(k, 0)
a = d["arena"]
print("%-22s decode %6.2f tok/s p50 %5.1f ms | prefill %6.0f ms | ALL hit %5.1f%% miss %5d pf %5d/%5d ev %6d read %5.1f GB wait %6.0f ms"
      " | DECODE miss %4d pf %4d/%4d ev %5d read %5.2f GB wait %5.0f ms (pf %4.0f) | RSS %4.1f GB" % (
    sys.argv[3], d["decode_tok_s"], d["ms_per_step"]["p50"], d["prefill_ms"], a["hit_rate"] * 100, a["misses"],
    a["prefetch_hits"], a["prefetch_issued"], a["evictions"], a["bytes_read"] / 1e9, a.get("wait_us", 0) / 1e3,
    dec["misses"], dec["pf_hits"], dec["pf_issued"], dec["evict"], dec["read_bytes"] / 1e9, dec["wait_us"] / 1e3, dec["wait_pf_us"] / 1e3,
    d["peak"]["rss"] / 1e9))
EOF
