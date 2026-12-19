#!/usr/bin/env python3
"""Offline replay of the selective prefill prefetch (perf-prefetch-mtp round).

Reads nemo JSONL logs written at --log-level debug (EngineConfig::record_events is on there)
and replays the lookahead vote filter from the per-layer vote histograms of the `layer`
events (kind "moe": cand, cand_hit, vote_all[16], vote_hit[16]; see src/diag/log.hpp). For
each vote threshold v (and optional top-B caps) it prints how many experts would have been
prefetched, how many of them the chunk then routed to (precision), and how much of the routed
union they cover (recall) -- without another SSD run.

Caveats (also in docs/reports/REPORT-perf-prefetch-mtp.md):
  * "prefetched" counts prefetch *targets*; a target already resident costs no read
    (arena prefetch_resident), so bytes saved <= (dropped targets) x span.
  * The histogram of a run made with a filter on is the same as with the filter off (votes
    come from router logits, which IO scheduling never changes), so any run can be replayed.
  * top-B is replayed from the histogram: whole vote buckets from the top, the partial bucket
    pro rata (the engine breaks ties by expert id) -> reported as approximate (~).
  * The first MoE layer of a forward has no router lookahead; with --prefetch-first-moe on, its
    candidates are the previous chunk's routed experts. It is reported on its own line.

Reads and the vote-ordered read budget (perf2-prefetch-budget round, REPORT-perf2-prefetch-budget.md):
  * Logs from builds with that round also carry vote_res / vote_res_hit [16] per layer event: the
    candidates already resident or loading when the prefetch was issued (no read). Then every row
    also reports READS (targets that needed a read), useful reads (later routed), wasted reads
    and an estimated GB (reads x --span-mb), and --budget B rows replay --prefetch-budget B:
    the selection by votes, highest first, resident targets free, at most B reads per layer
    call (partial bucket pro rata -> approximate). Older logs: the read columns are blank and
    --budget is skipped.
  * Residency is the base run's; a budgeted run changes what stays resident (fewer reads now can
    mean more misses later), so the A/B (tools/prefetch_budget_ab.sh) is the arbiter.

usage: prefetch_vote_replay.py LOG.jsonl [LOG2.jsonl ...] [--min-n 16] [--votes 1,2,3,4,6,8]
                               [--top-b 16,24,32] [--budget 16,32,64] [--span-mb 3.33] [--json]
"""
import argparse
import json
import sys

NB = 16  # MoeWaveInfo::kVoteBuckets


def load(paths, min_n):
    """-> (lookahead events, first-MoE events); each event = (vote_all, vote_hit, union)."""
    look, first = [], []
    for path in paths:
        fwd_rows = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get("ev") != "layer" or e.get("kind") != "moe":
                    continue
                key = (path, e.get("fwd"))
                fwd_rows.setdefault(key, []).append(e)
        for rows in fwd_rows.values():
            if not rows:
                continue
            first_blk = min(r.get("blk", 0) for r in rows)
            for r in rows:
                if r.get("n", 0) < min_n or "vote_all" not in r:
                    continue
                va, vh = r["vote_all"], r["vote_hit"]
                if len(va) != NB or len(vh) != NB:
                    continue
                vr, vrh = r.get("vote_res"), r.get("vote_res_hit")
                if not (isinstance(vr, list) and isinstance(vrh, list) and len(vr) == NB and len(vrh) == NB):
                    vr = vrh = None
                ev = (va, vh, int(r.get("union", 0)), vr, vrh)
                (first if r.get("blk", 0) == first_blk else look).append(ev)
    return look, first


def has_res(events):
    return bool(events) and all(e[3] is not None for e in events)


def replay_vote(events, v):
    """-> kept, hit, union, reads, useful_reads (reads None without residency)."""
    kept = hit = union = 0
    reads = useful = 0
    res_ok = has_res(events)
    for va, vh, u, vr, vrh in events:
        lo = max(1, v) - 1
        kept += sum(va[lo:])
        hit += sum(vh[lo:])
        union += u
        if res_ok:
            reads += sum(va[lo:]) - sum(vr[lo:])
            useful += sum(vh[lo:]) - sum(vrh[lo:])
    return kept, hit, union, (reads if res_ok else None), (useful if res_ok else None)


def replay_top_b(events, v, b):
    """top-B caps TARGETS (resident ones included), highest vote bucket first, partial bucket pro rata."""
    kept = hit = 0.0
    reads = useful = 0.0
    union = 0
    res_ok = has_res(events)
    for va, vh, u, vr, vrh in events:
        union += u
        room = float(b)
        for k in range(NB - 1, max(1, v) - 2, -1):  # highest vote bucket first
            if room <= 0:
                break
            if va[k] == 0:
                continue
            take = min(1.0, room / va[k])
            kept += va[k] * take
            hit += vh[k] * take
            if res_ok:
                reads += (va[k] - vr[k]) * take
                useful += (vh[k] - vrh[k]) * take
            room -= va[k] * take
    return kept, hit, union, (reads if res_ok else None), (useful if res_ok else None)


def replay_budget(events, v, b):
    """--prefetch-budget b (after vote threshold v): resident targets kept for free, at most b READS per
    layer call, highest vote bucket first, the partial bucket pro rata. Needs residency (vote_res)."""
    kept = hit = reads = useful = 0.0
    union = 0
    for va, vh, u, vr, vrh in events:
        union += u
        room = float(b)
        for k in range(NB - 1, max(1, v) - 2, -1):
            kept += vr[k]
            hit += vrh[k]
            nr, nr_hit = va[k] - vr[k], vh[k] - vrh[k]
            if room <= 0 or nr <= 0:
                continue
            take = min(1.0, room / nr)
            kept += nr * take
            hit += nr_hit * take
            reads += nr * take
            useful += nr_hit * take
            room -= nr * take
    return kept, hit, union, reads, useful


def rows_for(events, votes, top_bs, budgets=(), span_mb=3.33):
    out = []
    base_kept, base_hit, _, base_reads, base_useful = replay_vote(events, 1)

    def row(v, top_b, budget, approx, r):
        k, h, u, rd, us = r
        d = {"vote": v, "top_b": top_b, "budget": budget, "approx": approx, "kept": k, "hit": h, "union": u,
             "wasted": k - h, "precision": h / k if k else 0.0, "recall": h / u if u else 0.0,
             "kept_frac": k / base_kept if base_kept else 0.0, "hit_frac": h / base_hit if base_hit else 0.0,
             "reads": rd, "useful_reads": us, "wasted_reads": None, "read_frac": None, "useful_frac": None,
             "est_gb": None}
        if rd is not None:
            d["wasted_reads"] = rd - us
            d["read_frac"] = rd / base_reads if base_reads else 0.0
            d["useful_frac"] = us / base_useful if base_useful else 0.0
            d["est_gb"] = rd * span_mb / 1e3
        return d

    for v in votes:
        out.append(row(v, 0, 0, False, replay_vote(events, v)))
        for b in top_bs:
            out.append(row(v, b, 0, True, replay_top_b(events, v, b)))
        if has_res(events):
            for b in budgets:
                out.append(row(v, 0, b, True, replay_budget(events, v, b)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--min-n", type=int, default=16, help="only forwards of >= N tokens (default 16)")
    ap.add_argument("--votes", default="1,2,3,4,6,8", help="vote thresholds (1 = the plain union)")
    ap.add_argument("--top-b", default="", help="comma list of top-B caps to replay (approximate)")
    ap.add_argument("--budget", default="", help="comma list of --prefetch-budget values to replay (reads per layer; "
                    "needs vote_res in the log; approximate)")
    ap.add_argument("--span-mb", type=float, default=3.33, help="MB per expert read for est GB (live: 1.43 GB / 429 reads)")
    ap.add_argument("--json", action="store_true", help="one JSON object on stdout")
    a = ap.parse_args()
    votes = [int(x) for x in a.votes.split(",") if x.strip()]
    top_bs = [int(x) for x in a.top_b.split(",") if x.strip()]
    budgets = [int(x) for x in a.budget.split(",") if x.strip()]
    if any(v < 1 or v > NB for v in votes) or any(b < 1 for b in top_bs) or any(b < 1 or b > 512 for b in budgets):
        ap.error("votes must be 1..16, top-B >= 1, budget 1..512")
    look, first = load(a.logs, a.min_n)
    res = {"layer_calls": len(look), "first_moe_calls": len(first), "residency": has_res(look),
           "lookahead": rows_for(look, votes, top_bs, budgets, a.span_mb),
           "first_moe": rows_for(first, votes, top_bs, budgets, a.span_mb)}
    if a.json:
        json.dump(res, sys.stdout)
        print()
        return 0
    if not look and not first:
        print("no moe layer events with vote histograms (need --log-level debug and forwards of >= --min-n tokens)")
        return 1
    for name, rows, calls in (("lookahead (MoE layers 2..)", res["lookahead"], len(look)),
                              ("first MoE layer (cross-chunk)", res["first_moe"], len(first))):
        if not calls:
            continue
        print(f"{name}: {calls} layer calls of >= {a.min_n} tokens")
        print("  vote  top-B budget    kept   hit  wasted  precision  recall  kept/union-pf  hits/union-pf"
              "   reads useful wasted-rd  reads/union  useful/union  est GB")
        for r in rows:
            tb = (f"~{r['top_b']}" if r["top_b"] else "-").rjust(6)
            bu = (f"~{r['budget']}" if r["budget"] else "-").rjust(6)
            line = (f"  {r['vote']:>4} {tb} {bu} {r['kept']:>7.0f} {r['hit']:>5.0f} {r['wasted']:>7.0f}  "
                    f"{100 * r['precision']:>8.1f}%  {100 * r['recall']:>5.1f}%  {100 * r['kept_frac']:>12.1f}%  "
                    f"{100 * r['hit_frac']:>12.1f}%")
            if r["reads"] is not None:
                line += (f" {r['reads']:>7.0f} {r['useful_reads']:>6.0f} {r['wasted_reads']:>9.0f}  "
                         f"{100 * r['read_frac']:>10.1f}%  {100 * r['useful_frac']:>11.1f}%  {r['est_gb']:>6.2f}")
            print(line)
        if budgets and not res["residency"]:
            print("  (--budget rows skipped: this log has no vote_res; re-run the debug pass on a perf2-prefetch-budget build)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
