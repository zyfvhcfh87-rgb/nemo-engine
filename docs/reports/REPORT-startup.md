# Startup / load wall — instrumentation, parallel FP8 quant, scan trimming

Branch `startup` (base `d22b361`), worktree `~/nemo-engine-startup`, weights read-only. No decode,
budget-clamp, snapshot-validation or kernel changes. All real runs locked via
`tools/realrun_lock.sh`, worktree-local snapshot `build/ab_snap.bin` (never the shared cache file).

## What changed (file:line)

- `src/core/model.hpp:305–309, 465–466, 600–606` — `LoadPhase{name, at_us, dur_us}`, accessor
  `load_phases()` / `first_forward_prep_us()`; `Fp8Job`, `fp8_jobs_`, `dead_dense_dropped_`.
- `src/core/model.cpp:296–317` — `wref` no longer converts BF16→FP8 inline (was 112 tensors,
  2.61 GB BF16, scalar single-thread loop, **1982 ms**); it records an `Fp8Job` (codes row-independent).
- `src/core/model.cpp:318–348, 737` — `run_fp8_jobs()` after `bind_weights`: 256-row blocks claimed by
  all cores (same per-row FP8 math; verified bitwise — see below). Measured **143 ms**.
- `src/core/model.cpp:371–390, 591, 759, 800–988, 1640–1649` — phase marks: `lm_head_quantize/alloc`,
  `dense_quant`, `manifest_hash`, `schedule_alloc`, `bind_weights`, `fp8_quant_total`, `caches`,
  `dense_warm_join`, `drop_dead_pages_clamp`, `budget_clamp`, `arena_alloc`, `restore_submit`,
  `backend_create`, `register_dense`, `register_kv_const`, `restore_wait`, `make_resident`,
  `first_fwd_prep`, `ctor_end`; `load_mark()` appends (`763` area).
- `src/core/model.cpp:1014–1033` — `drop_dead_dense_pages()` idempotent flag: the second call in
  `register_regions()` after `join_dense_warm()` (70 ms page-table walk) is skipped; clamp call intact.
- `src/main.cpp:707–712, 688–698, 773, 1607` — `load_phase` debug event emission (per phase,
  `at_ms` from `load()` start, `ms` duration); model marks appended during prefill are flushed after the run.
- `src/main.cpp:418–457` — `resident_frac()` mincore split over page-aligned chunks (threads);
  `dense_resident_frac`/`experts_resident_frac` values unchanged, was 0.23+0.77 s at load and 1.00 s at exit.
- `src/main.cpp:526–528, 678, 1545, 1648–1673` — exit residency timed; summary frozen (`wall_us_frozen`,
  `frozen_summary`) before an explicit timed teardown so wall_ms semantics are unchanged and the
  `teardown` debug event (with `model_ms`) can precede the closing `summary` line.
- `src/diag/log.hpp:45–46`, `tests/test_diag.py:70–71` — `load_phase` documented + known event.
- `src/main.cpp:850` — init telemetry reports `cfg.warm_io_threads` (still 8; 16-thread test was not better).

## Phase breakdown — debug runs, same instrumented build before/after opt (single run each, shared box)

`--log-level debug --kernel-events off --backend metal --prompt 64 --tokens 64 --temp 0 --mtp off`.
Before = base code + marks; after = all changes. ms; `at_ms` in parentheses when relevant.

| phase | before | after |
|---|---|---|
| ws_open (manifest read+parse, mmap) | 138.4 | 144.5 |
| manifest_hash | 12.4 | 12.4 |
| lm_head_quantize (threaded) | 61.3 | 393.5 (box noise) |
| dense_quant (already parallel in base) | 186.1 | 185.6 |
| **bind_weights total** | **2249.0** | **770.2** |
| — fp8_quant_total (BF16→FP8) | 1982.3 | **142.7** |
| drop_dead_pages_clamp | 70.8 | 61.8 |
| register_dense (incl. 2nd drop) | 77.7 | 0.1 |
| arena_alloc + restore_submit | 0.2 + 1.7 | 0.2 + 1.6 |
| backend_create (Metal compile) | 55.4 | 75.3 |
| restore_wait | 2019.6 | 2098.0 |
| make_resident (largest arena) | 391.9 | 439.9 (394) |
| tokenizer | 126.8 | 128.4 |
| resident_frac dense (load) | 234.7 | 142.8 |
| resident_frac experts (load) | 773.6 | 393.4 |
| init event emitted at | 6161.0 | 4276.3 |
| prefill / decode | 331 / 1372 | 289 / 923 |
| residency_event_exit (mincore ×2) | 997.9 | 534.3 |
| teardown (model_ms) | 297.1 | 293.6 (254.4) |
| wall_ms (debug run) | 8863.7 | 6026.0 |

Why: parallel FP8 quant removes ~1.8 s of single-core scalar work; parallel mincore removes
~0.47 s at load and ~0.46 s at exit; the dead-page flag removes ~0.07 s. Restore already starts
1.6 ms after the clamp (no legal earlier point: clamp must follow dense warm/join + dead-page drop).
`--dense-warm-threads 0` debug variant wall 5278 ms (not adopted: default warm unchanged).

## Acceptance — info-level locked bench, 3 interleaved baseline/after pairs (shared box)

Baseline = `git archive d22b361` build (`build/base_src/build/nemo`); after = `build/nemo`.
`--prompt 64 --tokens 64 --temp 0 --mtp off --arena-warm-file build/ab_snap.bin`, warm snapshot,
`--log-level info --kernel-events off`. `real_s` is `/usr/bin/time -p` around the nemo process
inside the lock (excludes lock wait); `wall_ms` is the summary value.

| pair | wall_ms base → after | real_s base → after | p50 ms base → after | warm restored / misses |
|---|---|---|---|---|
| 1 | 13829.6 → 10496.9 | 14.01 → 10.71 | 17.57 → 14.75 | clamp: 5909, 760 → 5909, 310 |
| 2 | 12751.9 → 9196.5 | 12.91 → 9.41 | 14.76 → 14.86 | 7086, 0 → 7086, 0 |
| 3 | 12042.4 → 9732.1 | 12.37 → 9.95 | 14.69 → 14.74 | 7086, 0 → 7086, 0 |
| **median** | **12751.9 → 9732.1 (−3019.8 ms, −23.7%)** | **12.91 → 9.95 (−2.96 s)** | **14.76 → 14.75** | |

Decode p50 unchanged (code untouched). Pair 1 ran under other agents' memory pressure and exercised
the clamp: avail 24.5/30.0 GiB → effective 18.39/23.88 GiB (warn 1), clamp still sampled after
dense warm+join + dead-page drop; correctness unaffected. Restore wait varied 1.55–3.54 s with box load.

## Correctness

- Real weights, `--logits-dump` (`--prompt 16 --tokens 8 --temp 0 --mtp off`): sha256
  `6a192c93cdbf460346bb6189467d95b06379648e945714db186697975de3aeee` identical for baseline cold,
  after cold (`--arena-warm off`) and after warm (snapshot restored) → FP8 row-parallel is bitwise,
  cold==warm greedy unaffected.
- `tests/run_diag.sh all` warm-start CLI A/B: cold misses 16 / warm restored 448 entries, misses 0,
  greedy ids 24 equal; corrupt/missing/chat/SIGINT fallback ok.
- Suites (all green): metal 17/17 (176) ×2; orchestrator 17/17 (261) ×2; diag 12/12 (573) +
  san 7/7 (230); router 29/29 (553); kvsam 19/19 (18622).

## Gaps / not reduced

- **restore_wait** (1.55–3.5 s): 23.7–24.8 GB through 8 F_NOCACHE threads into freshly committed
  arena pages; bounded by page commitment/SSD and box contention. 16 threads measured no better
  (one pair 2275 vs 2107 ms), kept 8. Starting it earlier would break the documented clamp ordering;
  overlapping it with make_resident would break "restore spans written before the residency pass".
- **make_resident** (0.28–0.48 s calm, 1.2–1.8 s under memory pressure): the 24 GB arena region
  dominates (394 ms of 476 ms; 276 regions, small ones ~68 ms total). Batching regions in one command
  buffer would save <50 ms; skipped. Overlap with in-flight restore deliberately not done.
- **resident_frac diagnostics**: still ~0.53 s load + ~0.53 s exit after parallel mincore (~2× only;
  kernel page-table walk partly serializes). Sampling/skipping would change a documented diagnostic.
- **teardown** (~0.25–0.31 s): unchanged; `model_ms` 254 ms is freeing the 24 GB arena + MTLBuffer
  release, `ws` munmap/tokenizer/tracer ~40 ms; release order already backend-before-arena.
- **dense int8 quant** was already row-parallel in `d22b361` (186 ms, 4.23→2.18 GB, memory-bound);
  unchanged. Smaller untouched items: tokenizer 128 ms, manifest open/parse 144 ms, Metal compile
  55–75 ms.
- Debug phase runs are single-shot on a shared box (decode/p50 in those runs not comparable);
  acceptance uses the interleaved medians above. Box contention also moved restore/make_resident
  between pairs; per-pair deltas stayed −2.3 to −3.6 s.
