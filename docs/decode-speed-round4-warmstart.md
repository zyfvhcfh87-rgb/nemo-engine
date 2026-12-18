# Decode speed round 4 — warm-start arena + budget clamp (2026-12-18)

Merged `warm-start` (child commits `f650068`, `f567693`) on top of dense-int8 + spec-decode.
Conflict in main.cpp only (stats JSON fields + warnings/ctx check): unioned.

Implemented (see REPORT-warm-start.md in branch/merge for file:line detail):
- Snapshot v1: 96 B header + 16 B records LRU->MRU, FNV-1a 64 of manifest.json and body, atomic
  tmp+fsync+rename (0600), default path ~/.cache/nemo-engine/arena-warmstart.bin; restore is
  all-or-nothing (any check fails -> cold), reads MRU-first via private 8-thread F_NOCACHE
  ThreadedPreadReader, waited before make_resident; save on clean exit + chat turns (60 s default);
  never on error/interrupt.
- CLI: --arena-warm on|off (default on), --arena-warm-file, --arena-warm-save, --arena-warm-interval,
  --arena-warm-prefetched, --no-arena-warm.
- Memory-budget clamp: avail = (free+inactive+speculative)*page_size from host_statistics64 after
  dense load/warm; headroom = avail - (kv+indexer+gdp) - 6 GiB; effective = min(requested, max(headroom, 8 GiB));
  warns when clamped. Quiet box 24 GiB unclamped.

Suites on merged main: metal 17/17 (176) x2, orchestrator 16/16 (253), diag 12/12 (573) + 7/7 (230),
router 29/29 (553), kvsam 19/19 (18622).

## Parent re-verification (locked, merged build, mtp_prompt_en.txt, 64/64)

| | cold | warm (2nd run) |
|---|---|---|
| arena misses | 1055 | **0** |
| hit rate | 95% | **100%** |
| prefill 64 tok | 2189 ms | **523 ms** (4.2x) |
| decode p50 step | 19.69 ms | **16.23 ms** |
| decode tok/s | 49.5 | **62.4** |
| snapshot | – | 115,648 B written (~7,228 entries) |

Greedy chat sanity fine. Child also verified: greedy 64-token ids identical cold==warm==corrupt-fallback
(sha256 dcd40993...), corrupt header -> warn + cold fallback + identical output, chat warm restore
6916 entries/23.12 GB wait ~0.85 s (~27.8 GB/s), load-time peak RSS rises (~41.6 vs ~29.9 GB cold).

Caveat: warm restore moves ~24 GB of reads into load (~0.85 s) and raises load peak RSS; steady-state
eviction behavior unchanged; benefit is largest for repeated traffic / early tokens + prefill.
Hot-set frequency array (design optional) not added.
