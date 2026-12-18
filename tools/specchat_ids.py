#!/usr/bin/env python3
"""Greedy identity: compare generated token ids of two --log-level info logs.

Usage: tools/specchat_ids.py N PLAIN.jsonl AUTO.jsonl
Ids = the prefill phase first_token + every decode token event's ids. Prints both counts, whether
the first N ids are identical, and a short sha256 of the first N ids.
"""
import hashlib
import json
import sys


def ids(path):
    out = []
    with open(path) as f:
        for line in f:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("ev") == "phase" and e.get("name") == "prefill" and "first_token" in e:
                out.append(e["first_token"])
            elif e.get("ev") == "token" and e.get("phase") == "decode":
                out.extend(e.get("ids", []))
    return out


def main():
    n = int(sys.argv[1])
    a, b = ids(sys.argv[2]), ids(sys.argv[3])
    same = len(a) >= n and len(b) >= n and a[:n] == b[:n]
    h = hashlib.sha256(",".join(map(str, a[:n])).encode()).hexdigest()[:16]
    hb = hashlib.sha256(",".join(map(str, b[:n])).encode()).hexdigest()[:16]
    print(f"plain {len(a)} ids, auto {len(b)} ids, first {n} identical: {'yes' if same else 'NO'} "
          f"sha {h} / {hb}")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
