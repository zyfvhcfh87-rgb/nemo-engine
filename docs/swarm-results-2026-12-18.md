# Swarm round results — 2026-12-18 (5 levers, all merged to main)

Baseline before the swarm (live run, mtp off, arena 24576): decode 23.3-23.7 tok/s
(p50 40-42 ms/step), prefill 512 tok 16.2 s (31.5 tok/s).

| lever | merge | headline (locked real-weight benches) |
|---|---|---|
| 1 MTP chaining fix | `f36c36b` | acceptance 0.219 -> **0.561** depth-1 on English text (2.0 tok/step @ depth 2-3); still slower than plain (11.7 vs 24.3 tok/s on a short prompt) -> stays off by default; cheap GDP-replay rollback (39.6 -> 2-4 ms/commit) |
| 2 skip MTP in prefill | `5d104cd` | premise correction: mtp-off prefill never ran the MTP head; on the mtp-ON path prefill 15.8 -> 12.3 s (-22%, 32 -> 41 tok/s), 511 -> 8 mtp calls, byte-identical outputs |
| 3 lm-head int8 | `725b9c7` | **int8 readout default** (per-128-col scales): readout 6.15 -> 4.06 ms, decode 20.95 -> **26.8 tok/s** on the child's bench; faster sampler (0.67->0.33 ms; top_p 15.8->1.4 ms) |
| 4 arena/prefetch | `f331397` | arena > 24 GB collapses (26 GB -> ~3.4 s/step: memory pressure, not Metal); **default stays 24576** + startup warning > 60% RAM. Parallel demand reads (64-tok prefill -11%), top-16 lookahead default (misses -38%/-24%), 2-layer lookahead. Decode 20.2 -> 22.7 tok/s |
| 5 prefill union waves | `1305082` | 512-tok prefill **15.6-19.5 s -> 6.7-9.8 s** (median -59%); the 3.3 s outlier was dense first-touch/Metal residency, moved to load (+1.3 s load); decode unchanged |

## Merged result (this doc's commit, bench defaults = mtp off, arena 24576, int8 head, waves on)

| metric | before swarm | after swarm |
|---|---|---|
| decode (64/64) | 23.3 tok/s | **27.6 tok/s** (p50 35.5 ms/step, +18%) |
| prefill 512 tok | 16.2 s (31.5 tok/s) | **6.34 s (80.7 tok/s)** (-61%, 2.55x) |
| arena | hit 92-95%, 34.9k evictions (512/256 run) | hit 95%, **evictions 0** on 64/64, misses 1011 |
| RSS | 24.3 GB | 24.2 GB (27 GB on the 512 prefill) |
| chat sanity | coherent | coherent (int8 head default) |

## Integration notes (merge conflicts resolved by hand)

- model.cpp `moe_finish`: combined arena's demand warm-up (`arena.request` windows) and
  top-16 1/2-layer lookahead with prefill's expert-union wave path (wave_begin/wave_finish);
  sync path keeps batches, deferred path uses waves.
- arena.cpp: wave misses submitted with `IoPrio::Demand` after arena's prio API merge.
- backend_metal.mm matmul dispatch: wide (int8/wide-bf16) > token-tiled (n>1) > plain.
- main.cpp: union of all CLI flags (prefetch, waves, warm, lm-head, mtp).
- tests: union of lever-4 and wave test sections; one missing brace fixed.

## Still open

- MTP needs GPU-side routing or cheaper verify for speculative decoding to pay off on this
  hardware (acceptance is now good; per-token expert work makes verify expensive).
- llama.cpp has NemoChonk support merged (#35028, #35052) — parity oracle + benchmark
  target + stealable ideas (n_kv <= topk skip, jinja template, indexer scaling) = next.
- MXFP4 nibble order validated in practice (coherent output); CUDA-reference parity still
  the rigorous check.
