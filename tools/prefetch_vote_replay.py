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

usage: prefetch_vote_replay.py LOG.jsonl [LOG2.jsonl ...] [--min-n 16] [--votes 1,2,3,4,6,8]
                               [--top-b 16,24,32] [--json]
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
                ev = (va, vh, int(r.get("union", 0)))
                (first if r.get("blk", 0) == first_blk else look).append(ev)
    return look, first


def replay_vote(events, v):
    kept = hit = union = 0
    for va, vh, u in events:
        lo = max(1, v) - 1
        kept += sum(va[lo:])
        hit += sum(vh[lo:])
        union += u
    return kept, hit, union


def replay_top_b(events, v, b):
    kept = hit = 0.0
    union = 0
    for va, vh, u in events:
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
            room -= va[k] * take
    return kept, hit, union


def rows_for(events, votes, top_bs):
    out = []
    base_kept, base_hit, _ = replay_vote(events, 1)
    for v in votes:
        k, h, u = replay_vote(events, v)
        out.append({"vote": v, "top_b": 0, "approx": False, "kept": k, "hit": h, "union": u, "wasted": k - h,
                    "precision": h / k if k else 0.0, "recall": h / u if u else 0.0,
                    "kept_frac": k / base_kept if base_kept else 0.0, "hit_frac": h / base_hit if base_hit else 0.0})
        for b in top_bs:
            k2, h2, u2 = replay_top_b(events, v, b)
            out.append({"vote": v, "top_b": b, "approx": True, "kept": k2, "hit": h2, "union": u2, "wasted": k2 - h2,
                        "precision": h2 / k2 if k2 else 0.0, "recall": h2 / u2 if u2 else 0.0,
                        "kept_frac": k2 / base_kept if base_kept else 0.0, "hit_frac": h2 / base_hit if base_hit else 0.0})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--min-n", type=int, default=16, help="only forwards of >= N tokens (default 16)")
    ap.add_argument("--votes", default="1,2,3,4,6,8", help="vote thresholds (1 = the plain union)")
    ap.add_argument("--top-b", default="", help="comma list of top-B caps to replay (approximate)")
    ap.add_argument("--json", action="store_true", help="one JSON object on stdout")
    a = ap.parse_args()
    votes = [int(x) for x in a.votes.split(",") if x.strip()]
    top_bs = [int(x) for x in a.top_b.split(",") if x.strip()]
    if any(v < 1 or v > NB for v in votes) or any(b < 1 for b in top_bs):
        ap.error("votes must be 1..16, top-B >= 1")
    look, first = load(a.logs, a.min_n)
    res = {"layer_calls": len(look), "first_moe_calls": len(first),
           "lookahead": rows_for(look, votes, top_bs), "first_moe": rows_for(first, votes, top_bs)}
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
        print("  vote top-B    kept   hit  wasted  precision  recall  kept/union-pf  hits/union-pf")
        for r in rows:
            tb = (f"~{r['top_b']}" if r["approx"] else "-").rjust(5)
            print(f"  {r['vote']:>4} {tb} {r['kept']:>7.0f} {r['hit']:>5.0f} {r['wasted']:>7.0f}  "
                  f"{100 * r['precision']:>8.1f}%  {100 * r['recall']:>5.1f}%  {100 * r['kept_frac']:>12.1f}%  "
                  f"{100 * r['hit_frac']:>12.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
