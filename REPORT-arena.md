# REPORT: arena size + prefetch / eviction tuning (lever 4)

Branch `arena-prefetch`, on top of `8827cc3`. Real-weight runs on the 64 GB M5 Max, all through
`tools/realrun_lock.sh` (one nemo process at a time machine-wide). The weights dir was only read.
"before" = a `git archive` build of `8827cc3` (`build/base_src/build/nemo`); "after" = this branch.

## TL;DR

1. **The arena cannot grow past 24 GiB on this machine.** At 26, 28 and 32 GiB decode collapses
   from ~41 ms/step to **2.8-3.6 s/step (0.3 tok/s)**, the same in both binaries. The hit/miss
   counters are identical to the 24 GiB run (no extra misses, 0 evictions). RSS falls *below* the
   arena bytes in use, so this is memory pressure on the GPU-bound set (arena + dense mapping),
   not IO. The cliff sits between 24 and 26 GiB under the desktop load during the runs
   (4 other agents, Discord, Hermes, ...). **Default stays 24576 MiB.** A new init warning fires
   when arena + dense + caches exceed 60% of RAM (26 GiB plans 60.6%, 24 GiB plans 57.5%).
2. **Decode is not mainly streaming-bound at 24 GiB.** A new counter (`wait_us`) measures the time
   the host actually blocks in `fetch()`. Decode stall per step is **7.9 ms of ~41 ms** on the
   64/64 bench (a cold arena, all misses compulsory) and **2.4 ms of ~40 ms** on 512/256 (the
   prefill warms most experts). That is the ceiling for this lever: ~19% / ~6% of a step. The
   other ~33-38 ms is GPU compute + syncs + the 7.9 ms readout. (The live-run "moe 94.5% of layer
   time" counts the host waiting for the *GPU* inside `moe_finish`, not IO.)
3. **What helped (all pure IO scheduling: logits bitwise-identical, tested):**
   - **Demand-priority, parallel misses** (`ExpertArena::request()` + 2-queue reader + promote):
     prefill 64 tok **7388 -> 6572 ms (-11%)**, median of 3 interleaved. Decode stall
     560 -> 497 ms per 63 steps.
   - **Wider lookahead, top-16 instead of top-10** (`--prefetch-width 16`, new CLI default): decode
     misses **660 -> 406 (-38%)** on 64/64 and **902 -> 689 (-24%)** on 512/256; stall per step
     7.9 -> 6.7-7.0 ms and 2.39 -> 1.92 ms; p50 step 41.2 -> 39.6 ms (median of 3, 64/64), neutral
     on 512/256 (40.1 vs 40.0). The cost is +11-31% SSD reads.
   - **Net, before vs after** on the brief's bench (3 interleaved runs, median): p50 **43.72 ->
     40.22 ms**, decode **20.20 -> 22.69 tok/s**, arena hit 92.0% -> 94.8% (§6). The earlier matrix
     put it at 41.9 -> 39.6 ms. Expect 1.5-3.5 ms per step, run-to-run noise being ~1 ms.
4. **What did not help (measured, left off):** 2-layer lookahead, demoting mispredicted
   prefetches (LFU-ish eviction), F_NOCACHE, io-threads 2/8/16. Section 4 has the numbers.

## 1. Arena size curve

Bench: `nemo bench --backend metal --mtp off --prompt 64 --tokens 64 --log-level info
--kernel-events off --arena-mb N` (through `tools/arena_bench.sh`, which adds `--log-file` and sums
the per-token arena deltas into DECODE columns). Slots = budget / 3,342,336 B.

| arena | slots | binary | decode tok/s | p50 ms/step | hit | misses | evictions | read | peak RSS |
|---|---|---|---|---|---|---|---|---|---|
| 16 GiB | 5140 | before | 22.37 | 43.7 | 89.9% | 2202 | 3123 | 27.6 GB | 18.9 GB |
| 16 GiB | 5140 | after\* | 23.82 | 41.6 | 90.0% | 2200 | 3121 | 27.6 GB | 18.9 GB |
| 24 GiB | 7710 | before | 23.63 / 22.85 / 23.02 / 23.27 | 40.7 / 42.0 / 41.9 / 41.1 | 92.0% | 1758 | **0** | 24.1 GB | 24.2-25.9 GB |
| 24 GiB | 7710 | after\* | 22.50 / 23.87 / 22.54 / 22.41 | 41.6 / 41.2 / 40.8 / 41.4 | 92.0% | 1758 | 0 | 24.1 GB | 25.2-25.8 GB |
| 26 GiB | 8352 | after\* | **0.37** | **2811.8** | 92.0% | 1758 | 0 | 24.1 GB | 23.6 GB |
| 28 GiB | 8995 | before | **0.30** | **3402.5** | 92.0% | 1758 | 0 | 24.1 GB | 24.2 GB |
| 28 GiB | 8995 | after\* | **0.29** | **3424.6** | 92.0% | 1758 | 0 | 24.1 GB | 21.9 GB |
| 32 GiB | 10280 | before | **0.29** | **3557.2** | 92.0% | 1758 | 0 | 24.1 GB | 23.3 GB |

\* "after" here is the branch with `--prefetch-width` still at 10 (the curve was run before the
width default changed), so only the demand-request path differs from "before".

How to read it:
- On 64/64 the 24 GiB arena never fills: 1758 demand misses + 5459 prefetch reads = 7217 slots of
  7710, with 0 evictions. **Every miss is compulsory** (first touch), so no budget can remove it.
  The 16 -> 24 GiB gain is the capacity misses going away (3123 evictions -> 0).
- At 26 GiB and up, the arena and miss counters are byte-identical to 24 GiB, but every step
  takes ~3.4 s. Arena IO stall in those runs is ~1 s of a 212 s decode. Step 1 is already slow.
  RSS (21.9-23.6 GB) stays below the 24.1 GB of arena slots in use, so pages are leaving the
  process. Swap use at the time was 2.7 of 4 GB, with 17-25% system-wide free. Metal limits on
  this device: `maxBufferLength` 38.9 GiB and `recommendedMaxWorkingSetSize` 51.8 GiB, both above
  arena + dense. So this is not a Metal size limit. The planned GPU-bound set (dense 13.66 GB +
  arena + KV) crosses what the machine can keep resident next to everything else, and each GPU
  submission then faults the pages back in.
- I stopped the curve after `before` 32 GiB and skipped `after` 32 GiB: it would have added
  ~4 minutes of machine-wide swapping while other worktrees were running, to show the same collapse.

The capacity-bound regime is 512-token prompt + 256 tokens at 24 GiB, 2 runs per config:

| config | p50 ms | decode tok/s | hit (all) | misses all / decode | evictions all / decode | read all / decode | decode stall |
|---|---|---|---|---|---|---|---|
| before | 40.2 / 40.2 | 24.60 / 24.70 | 97.2% | 2807 / 902 | 2942 / 2696 | 35.6 / 9.01 GB | n/a |
| after, width 10 | 40.1 / 40.2 | 24.16 / 24.78 | 97.2% | 2807 / 902 | 2942 / 2696 | 35.6 / 9.01 GB | 610 / 617 ms |
| after, width 16 (default) | 39.9 / 40.1 / 40.9 | 23.95 / 24.64 / 23.44 | 98.0% | 2033 / 689 | 4618 / 3539 | 41.2 / 11.83 GB | 489 / 502 / 537 ms |

Live run #1 reported 34,885 evictions for 512+256. That run used `--mtp auto`, which does ~4
forwards per step. With `--mtp off` the same bench evicts 2942.

## 2. Where the decode time goes (the ceiling for this lever)

`ArenaStats::wait_us` is wall time blocked inside `fetch()` on an in-flight read, whether a demand
miss or a late prefetch. `wait_prefetch_us` is the late-prefetch part. Per decode step:

| bench (24 GiB) | p50 step | arena stall / step | of which late prefetch | decode misses / step |
|---|---|---|---|---|
| 64/64, width 10 | ~41 ms | 7.9 ms | ~0.6 ms | 10.5 |
| 64/64, width 16 | ~39.6 ms | 6.7-7.0 ms | ~1-2 ms | 6.4 |
| 512/256, width 10 | ~40 ms | 2.4 ms | ~0.1 ms | 3.5 |
| 512/256, width 16 | ~40 ms | 1.9 ms | ~0.2 ms | 2.7 |

A perfect arena (zero stall) would therefore give at most ~33 ms/step (~30 tok/s) on the cold 64/64
bench and ~38 ms/step (~26 tok/s) on 512/256. The other ~32-38 ms is GPU compute (dense weights,
readout 7.9 ms) and host syncs, which belong to other levers.

**Read latency probe** (`tools/pread_probe.cpp`, 64 random 3,342,336 B spans of experts.bin, run
under the lock):

```
A  1 thread whole span             n= 64  p50     478 us  p90     518 us  mean     436 us  ->  6.99 GB/s per span
B  split 2 threads                 n= 64  p50     484 us  p90     509 us  mean     454 us  ->  6.91 GB/s per span
B  split 4 threads                 n= 64  p50     505 us  p90     550 us  mean     432 us  ->  6.62 GB/s per span
B  split 8 threads                 n= 64  p50     518 us  p90     556 us  mean     454 us  ->  6.45 GB/s per span
C  F_NOCACHE whole span            n= 64  p50     469 us  p90     502 us  mean     421 us  ->  7.13 GB/s per span
D  re-read A's spans (cache-hot)   n= 64  p50     136 us  p90     160 us  mean     140 us  -> 24.54 GB/s per span
E  8 concurrent whole spans x 8 rounds: 12.30 GB/s aggregate
```

- One cold expert costs ~0.48 ms. Splitting a read across threads does not lower that latency.
- Bandwidth is not the limit: decode reads 2.5-4.6 GB/s against 12.3 GB/s available.
- A page-cache hit costs 0.14 ms. That is why F_NOCACHE is off by default: experts evicted from
  the arena are often still in the page cache.
- Decode misses are spread thin, ~0.4 per MoE layer per token, so most layers that miss pay one
  full read latency. Only fewer misses help; more parallelism does not.

## 3. What changed (code)

| file | change |
|---|---|
| `src/core/arena.hpp/.cpp` | `IoPrio {Demand, Prefetch}`. New `ExpertReader::read_async_prio()` and `promote()` virtuals; their defaults keep old readers working. `ThreadedPreadReader` gets two FIFO queues (Demand drained first) and `promote(dst)`. New `ExpertArena::request(layer, ids)`: a non-blocking demand warm-up that counts as misses at first `fetch`, promotes queued prefetches, never evicts pins or its own claims, and caps itself at half the arena in flight. `fetch()` promotes a still-queued prefetch it needs now. New `end_layer(layer)` plus `ArenaConfig::demote_unused_prefetch` (off by default). New stats: `demand_issued`, `promoted`, `prefetch_wasted`, `wait_us`, `wait_count`, `wait_prefetch_us`. `check_invariants()` also checks free-slot flags. |
| `src/core/model.cpp/.hpp` | `moe_finish`: `request()` the first window of the layer's experts (W = max(batch, 8)) before the lookahead prefetch, and the next window after each batch is pinned, so the reads overlap compute. `end_layer()` after the fetches. Lookahead is `prefetch_width`-wide and optionally 2 layers deep (`next_moe(bi, 1)` plus a second gate matvec `pl2`). New `EngineConfig`: `prefetch_depth` (1), `prefetch_width` (0 = top_k), `demand_request` (true), `demote_unused_prefetch` (false), `io_nocache` (false). The EngineConfig defaults keep the library and test behaviour except `demand_request`. New `ArenaEvent::Request`. |
| `src/main.cpp` | Flags `--prefetch-depth`, `--prefetch-width` (**CLI default 16**), `--no-demand-request`, `--demote-unused-prefetch`, `--io-nocache`. The new stats go in the `arena` JSON and the per-token events (`wait_us`, `wait_pf_us`, `wasted`). A 60%-of-RAM init warning for Metal. The `arena_mb` default is **unchanged at 24576**, with a comment pointing here. |
| `tools/arena_bench.sh` | One locked bench run plus a one-line summary with decode-phase arena deltas. |
| `tools/pread_probe.cpp` | The NVMe/page-cache latency probe above. |
| tests | 4 new arena tests (see §5) and an orchestrator equivalence case. |

## 4. Each tweak, with numbers

All rows: 24 GiB, `--mtp off`. "stall" = decode-phase `wait_us` summed over the run.

### 4.1 Demand request: parallel misses at Demand priority (ON by default)

The old path issued the next layer's prefetch, then called `fetch()` on each expert in turn,
blocking on every miss. That serialized a layer's misses, and with a FIFO pool each miss also queued
behind up to 10-16 prefetch reads. Now all misses of the window are issued at once, ahead of
prefetches. Queued prefetches the layer needs now are promoted.

| 64/64 | p50 ms | decode tok/s | prefill ms | decode stall |
|---|---|---|---|---|
| `--no-demand-request` (2 runs) | 41.1 / 41.7 | 23.03 / 22.92 | 5211 / 5242 | 562 / 559 ms |
| default (2 runs) | 40.5 / 40.6 | 24.01 / 23.72 | 4890 / 5220 | 499 / 494 ms |
| before, `8827cc3` (matrix, 3 runs) | 41.9 / 42.3 / 41.1 | 23.02 / 16.24 / 23.27 | 7388 / 7309 / 7439 | n/a |
| after, width 10 (matrix, 3 runs, interleaved with the row above) | 41.2 / 40.8 / 41.4 | 23.87 / 22.54 / 22.41 | 6500 / 6572 / 6793 | 514 / 519 / 529 ms |

Hit and miss counts are unchanged (1758/1758). A requested slot counts as a miss at its first
fetch, so the hit rate stays honest. On 512/256 the counts are identical too (2807), and prefill
is within noise (17.6-19.1 s both ways).

### 4.2 Prefetch width: top-K of the lookahead router (CLI default 16)

The lookahead is accurate when it fires: 1362 of 1424 decode prefetches were used. But it covers
only ~67% of the cold experts a step needs. Predicting more per token raises coverage.

| 64/64 (3 interleaved runs each) | p50 ms | decode misses | decode prefetch hit / issued | decode reads | decode stall | evictions |
|---|---|---|---|---|---|---|
| width 10 | 41.2 / 40.8 / 41.4 | 660 | 1362 / 1424 | 6.97 GB | 514-529 ms | 0 |
| width 12 | 41.2 / 41.2 / 41.1 | 547 | 1475 / 1578 | 7.3 GB | 450-472 ms | 0 |
| **width 16** | **39.6 / 39.3 / 40.8** | **406** | 1628 / 1710 | 9.0 GB | 363-441 ms | 307 |
| width 24 (1 run) | 39.7 | 390 | 1816 / 2037 | 12.8 GB | 487 ms | 1435 |

Width 24 starts evicting useful experts and its stall goes back up, so I chose 16. On 512/256
(table in §1) width 16 cuts decode misses 24% and stall 19%, and p50 is unchanged.

### 4.3 2-layer lookahead (OFF)

`--prefetch-depth 2` also applies N+2's router to N's shortcut input and prefetches the result.

| 64/64 | p50 ms | decode misses | decode reads | stall |
|---|---|---|---|---|
| depth 2 (3 runs) | 42.0 / 42.2 / 41.8 | 466 | 8.3-8.5 GB | 416-483 ms |
| depth 2 + width 16 (3 runs) | 43.5 / 41.3 / 52.8 | 404 | 12.6 GB | 314-507 ms |

Depth 2 gives fewer misses than width 10 but more than width 16, and costs an extra gate matvec
per layer plus more reads. p50 was no better in any run.

### 4.4 Eviction: demote unused prefetches, LFU-ish protection of used experts (OFF)

`end_layer(L)` moves slots of L that were prefetched but never fetched to the LRU end, so a
misprediction becomes the next victim instead of displacing an expert that was used. This only
matters with evictions, so it was tested on 512/256 (2 runs each):

| 512/256 | p50 ms | decode misses | decode prefetch hit / issued | decode reads | evictions | stall |
|---|---|---|---|---|---|---|
| LRU, width 10 | 40.1 / 40.2 | 902 | 1507 / 1794 | 9.01 GB | 2942 | 610-617 ms |
| demote, width 10 | 40.2 / 40.2 | 896 | 1098 / 2771 | 12.26 GB | 3918 | 585-591 ms |
| LRU, width 16 | 39.9 / 40.1 | 689 | 2058 / 2850 | 11.83 GB | 4618 | 489-502 ms |
| demote, width 16 | 39.9 / 40.2 | 591 | 1351 / 5494 | 20.34 GB | 7314 | 415-423 ms |

- Demoted experts get evicted and then **re-prefetched** a few tokens later: a misprediction at
  token t is often a correct prediction at t+1. Reads grow +36% to +72% for no p50 gain.
- Plain LRU, which inserts prefetches at MRU, is the better policy at this hit rate. The
  mechanism stays in the code (off), with a deterministic test.

### 4.5 IO threads and F_NOCACHE (unchanged: 4 threads, page cache on)

| 64/64, 1 run each | decode tok/s | p50 ms | decode stall |
|---|---|---|---|
| io 2 | 24.96 | 39.4 | 462 ms |
| io 4 (default, 3 runs) | 24.01 / 23.72 / 24.48 | 40.5 / 40.6 / 39.9 | 487-499 ms |
| io 8 | 24.33 | 40.2 | 510 ms |
| io 16 | 24.16 | 40.7 | 513 ms |
| `--io-nocache` | 24.67 | 40.1 | 478 ms |
| 512/256 width 16 page cache / `--io-nocache` | 23.44 / 24.51 | 40.9 / 40.7 | 537 / 531 ms |

All within run-to-run noise (±0.5 tok/s, ±1 ms p50). The probe explains why:
- **io-threads:** misses come ~0.4 per layer, so queue depth is rarely above 1-2.
- **F_NOCACHE:** single-read latency is the same. Keeping the page cache lets an evicted expert
  come back in 0.14 ms instead of 0.48 ms. Its memory is reclaimable, unlike the arena.

## 5. Chosen defaults

| knob | default | grounded in |
|---|---|---|
| `--arena-mb` | **24576 (unchanged)** | 24 GiB is the largest size that runs; 26/28/32 GiB collapse to 0.3 tok/s (§1). Do not raise it on a 64 GB machine that runs other apps. |
| demand request | on (EngineConfig + CLI) | prefill 64 tok -11%, decode stall -11%, counters identical (§4.1) |
| `--prefetch-width` | **16 (CLI only; EngineConfig keeps top_k)** | decode misses -38% / -24%, stall -15-20%, p50 -1.6 ms on 64/64 (§4.2) |
| `--prefetch-depth` | 1 | depth 2: no p50 gain, more reads (§4.3) |
| eviction | plain LRU | demotion: more reads, no gain (§4.4) |
| `--io-threads` | 4 | flat (§4.5) |
| F_NOCACHE | off | flat; the page cache is a cheap second tier (§4.5) |

Width 16 caveat: on 64/64 it also fills the last 1.7 GB of the 24 GiB arena that width 10 leaves
untouched, so peak RSS is ~1.5 GB higher (27.1 vs 25.7 GB). A long session fills the arena
whatever the width, so the steady-state footprint is the same. But on this machine 24 GiB is
already close to the cliff. If the box is under heavy memory load, `--prefetch-width 0` together
with a smaller arena (20-22 GiB) is the conservative setting.

## 6. Verbatim before / after

Command (the brief's exact bench), 3 interleaved rounds of before / after (default) / after
with `--prefetch-width 0` (width 10), 24 GiB:

```
tools/realrun_lock.sh <bin> bench --weights-dir /Users/razvan-constantinbotezatu/nemo-engine/weights --backend metal \
  --mtp off --arena-mb 24576 --prompt 64 --tokens 64 --log-level warn --kernel-events off [--prefetch-width 0]
```

| | round 1 (7 foreign procs) | round 2 (0) | round 3 (0) | **median** |
|---|---|---|---|---|
| before `8827cc3`: p50 ms / decode tok/s | 47.30 / 18.14 | 43.72 / 20.20 | 41.99 / 21.63 | **43.72 / 20.20** |
| after (default, width 16) | 40.93 / 21.96 | 40.22 / 23.05 | 40.14 / 22.69 | **40.22 / 22.69** |
| after, width 10 | 40.22 / 23.75 | 44.15 / 22.09 | 40.48 / 23.18 | **40.48 / 23.18** |

"Foreign procs" are orphaned synthetic `nemo bench` processes from other worktrees that were
spinning at ~85% CPU each (see §8, gap 7). Prefill in this set is 5.6-12.8 s for every binary
because of cold page cache and the shared machine; compare prefill using §4.1, not here.

Verbatim, round 3 (quiet machine):

before (`build/base_src/build/nemo`, `8827cc3`):
```
bench: backend metal | prompt 64 tok, prefill 11928.6 ms (5.4 tok/s) | generated 64 tok in 63 steps, decode 2912.1 ms (21.63 tok/s)
[stats] prompt 64 tok (reused 0) | generated 64 tok in 63 steps | prefill 5.4 tok/s | decode 21.63 tok/s
[stats] ms/step p50 41.99 p99 69.38 max 69.38
[stats] ms/token p50 41.99 p95 60.15 p99 69.38 | slow steps 0 | arena hit 92.0% (20149/21907), evictions 0, read 24121.6 MB
[stats] MTP off: acceptance 0.000, 0.00 tok/step | KV 0.67 MB | RSS 25473.3 MB (peak 25473.2 MB)
[stats] layer time: gdp 0.2% (11 us/call) dsa 0.1% (21 us/call) moe 96.2% (7929 us/call) dense 0.0% (3 us/call) readout 3.6% (8225 us/call)
```
after (`build/nemo`, this branch, defaults):
```
bench: backend metal | prompt 64 tok, prefill 11481.8 ms (5.6 tok/s) | generated 64 tok in 63 steps, decode 2776.5 ms (22.69 tok/s)
[stats] prompt 64 tok (reused 0) | generated 64 tok in 63 steps | prefill 5.6 tok/s | decode 22.69 tok/s
[stats] ms/step p50 40.14 p99 70.22 max 70.22
[stats] ms/token p50 40.14 p95 59.57 p99 70.22 | slow steps 0 | arena hit 94.8% (20768/21907), evictions 307, read 26795.5 MB
[stats] MTP off: acceptance 0.000, 0.00 tok/step | KV 0.67 MB | RSS 27097.3 MB (peak 27097.3 MB)
[stats] layer time: gdp 0.2% (13 us/call) dsa 0.1% (23 us/call) moe 96.0% (7600 us/call) dense 0.0% (3 us/call) readout 3.7% (8288 us/call)
```
after, `--prefetch-width 0`:
```
bench: backend metal | prompt 64 tok, prefill 11279.3 ms (5.7 tok/s) | generated 64 tok in 63 steps, decode 2717.4 ms (23.18 tok/s)
[stats] prompt 64 tok (reused 0) | generated 64 tok in 63 steps | prefill 5.7 tok/s | decode 23.18 tok/s
[stats] ms/step p50 40.48 p99 59.70 max 59.70
[stats] ms/token p50 40.48 p95 57.09 p99 59.70 | slow steps 0 | arena hit 92.0% (20149/21907), evictions 0, read 24121.6 MB
[stats] MTP off: acceptance 0.000, 0.00 tok/step | KV 0.67 MB | RSS 24918.0 MB (peak 24917.9 MB)
[stats] layer time: gdp 0.1% (9 us/call) dsa 0.1% (18 us/call) moe 96.1% (7472 us/call) dense 0.0% (2 us/call) readout 3.7% (7989 us/call)
```

Verdict: the new code is **-3.5 ms p50 (-8%)** against `8827cc3` on the medians. Width 16 vs 10
is within noise on p50 here (40.22 vs 40.48). Its effect shows in the deterministic counters:
arena hit 92.0% -> 94.8%, 1758 -> 1139 misses. The earlier 3-run matrix in §4.2 has it at -1.6 ms.

## 7. Tests

- **`make -B test-router`:** 21/21 tests, 231 checks (was 17/188). New tests:
  - `reader: demand before prefetch; promote()`: 1 worker parked inside job 0's completion; queue
    P1, P2 (Prefetch) and D1 (Demand); promote P2. The completion order must be D1, P2, P1.
  - `request(): demand warm-up counts misses; guards`: a requested slot counts as a miss on first
    fetch and a hit after that. Hits, misses and bytes match a plain-fetch arena on the same
    sequence. `request()` never evicts a pin or its own claims, caps in-flight reads at half the
    slots, and leaves unknown experts to `fetch()`.
  - `request(): parallel demand reads, promotion, cap`: a gated reader sees 3 demand reads
    pending at once next to 2 prefetches. Queued prefetches are promoted by both `request()` and
    `fetch()`, and the cap is 8 of 16 slots.
  - `end_layer(): unused prefetch demoted to LRU end`: with demotion on, the misprediction is
    evicted first. Off is plain LRU. An unused prefetch evicted under LRU still counts as wasted.
- **`make -B test-router-san`:** TSan and ASan+UBSan, 21/21 each. TSan caught a race in my *test*
  (an unsynchronized `promotions` counter read in a spin loop), now fixed with `std::atomic`.
- **`tests/run_orchestrator.sh all`:** 12/12, 195 checks, in both opt and ASan/UBSan. The new case
  runs depth 2 + width 16 + demotion + an async reader, then demand request off. Logits are
  bitwise equal to the sync baseline over 9 forwards, and prefetch(N+1) still comes before
  fetch(N+1) in every forward.
- **`tests/run_metal.sh all`:** 11/11 tests, 134 checks, in both opt and ASan/UBSan.
- **`tests/run_diag.sh opt` / `san`:** 9/11 (512 checks) and 4/6 (173 checks). The **same 2 fail
  on untouched `8827cc3`** (checked by running `build/base_src/tests/run_diag.sh opt`):
  `chat mtp: MTP on by default` and `layer kinds complete` (no `mtp` kind). `ed8a277` flipped
  `--mtp` to off without updating `test_diag.py`. I left these alone because the MTP worktree
  owns them. No sanitizer reports.
- **Fixed a test bug that leaks processes:** `test_harness_killed` ran
  `pkill -f "--log-file …"`. BSD pkill rejects a pattern that starts with `--`
  (`pkill: illegal option -- -`), so the CPU engine (`--tokens 100000`) survived every run of
  the suite as an orphan at ~85% CPU. I fixed it to `pkill -f -- <pattern>` in
  `tests/test_diag.py`. After the fix my run left no orphan; HEAD's copy left one, which I killed
  (it was in this worktree).

## 8. Gaps

1. **Where the cliff sits depends on machine load.** The 26/28/32 GiB collapse was measured with
   4 other agents plus desktop apps running. On an idle machine (live run #1 had 90% free at
   start) 26-28 GiB might hold. I did not sample `vm_stat` during a collapsing run, to avoid more
   machine-wide swapping, so "memory pressure" is inferred from RSS < arena-in-use, swap use and
   the Metal limits being far away.
2. **The wired footprint includes dead weight.** Metal binds the whole arena buffer (including
   never-used slots) and the whole 13.66 GB `dense.bin` mapping (vision encoder, MTP head and
   all 262k embedding rows included) as GPU buffers. Binding only the text-path dense ranges, or
   growing the arena in chunked MTLBuffers, could give back several GB. That headroom matters more
   than any policy here.
3. **A memory-aware arena default** (size the arena from free memory at startup) would beat a
   fixed 24 GiB. I only added a warning, because clamping is a behaviour change for the parent to
   decide.
4. **Compulsory misses dominate short sessions.** Nothing in this round warms experts before
   they are first selected. A persistent warm start would: dump the arena's key list at exit and
   prefetch it at the next start.
5. **Noise.** Mean decode tok/s swung 16-25 between identical runs because other worktrees shared
   the GPU. I compared median p50 plus the deterministic counters (misses, reads, evictions) and
   the stall timer. Differences under ~1 ms p50 are not resolved.
6. **No CPU-backend measurement.** The CPU path uses B = 1 and windows of 8. The tests show it
   correct and bitwise-identical, but it was not timed on real weights.
7. **Orphaned engines in other worktrees.** During this session 2-7 orphaned synthetic
   `nemo bench --backend cpu --tokens 100000` processes from `nemo-engine-batch`,
   `nemo-engine-mtpskip` and `nemo-engine-prefill` (`opt_logs_killed` dirs, made by the pkill bug
   above) ran at ~85% CPU each. I did not touch them, being outside this worktree. They were gone
   by the last A/B rounds. Other worktrees need the one-line `test_diag.py` fix too.
