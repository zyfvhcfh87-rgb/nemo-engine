# MTLResidencySet spike — can a residency set raise the expert-arena ceiling (24 → 40 GB)?

Date: 2026-12-18 (03:20–04:05 CET). Machine: Apple M5 Max, 64 GiB unified, macOS 27.2.1 (build 26B131), Xcode SDK `MacOSX.sdk`.
All probe code/results: `/Users/razvan-constantinbotezatu/.hermes/cache/scratch/residency-spike/` (nothing in `~/nemo-engine` was modified).
Engine sources read only: `REPORT-arena.md`, `REPORT-prefill-batch.md` (§2.5/§3.x), `docs/design-notes.md` §1, `src/core/arena.cpp` (lines 113–126), `src/core/backend_metal.mm` (lines 159–213), `src/main.cpp` (lines 630–646).

## Verdict (short)

1. **`MTLResidencySet` exists, compiles and works on this OS/GPU, but it does not raise the usable arena budget.** With it, as without it, an arena of 12→36 GiB (and dense 13.7 GiB + arena 28 GiB = **41.7 GiB** GPU-bound total) allocates and reads at 440–543 GB/s on a quiet box; the failure point is unchanged.
2. **It is a pre-populator, not a pin.** `requestResidency` wires the pages out-of-band (async; 0.5–0.8 s per 4 GiB) so the first GPU sweep runs at ~450 GB/s instead of ~55 GB/s (faulting) — but after ~1–5 s of GPU idleness `vm_stat` shows `wire_count` fall back to baseline and the pages become `active` in **both** modes (`set` and `no-set`), and the next 2 GiB read drops to 7–13 GB/s before recovering. A 6 GiB host-memory press produced the same drop in both modes. The set changes *when* pages are populated, never *how long* they stay pinned.
3. **The ceiling is RAM headroom.** The 24→26 GiB collapse in `REPORT-arena.md` happened with ~24–27 GiB of other stuff resident (agents, desktop); our 41.7 GiB total was fine only because the box had 46.7 GiB reclaimable at start and still 7.2 GiB left at the peak, with 0 swapouts and flat compressor. Residency sets cannot buy headroom.
4. Two real Metal limits do exist and matter: `maxBufferLength` **38.88 GiB** (a single 39 GiB `newBufferWithBytesNoCopy` returns nil; 38 GiB works) and `recommendedMaxWorkingSetSize` 51.84 GiB (not reached). Any arena > 38.88 GiB must be split into several MTLBuffers; chunked 4 GiB buffers are fine.
5. Recommendation: budget the arena from **measured `avail = free+inactive+speculative` at startup after dense is loaded**, minus KV/indexer/GDP, minus a 6 GiB reserve. On this quiet box that gives **bf16 dense (12.72 GiB): 27 GiB** (measured OK up to 29 GiB; keep 24 for ordinary desktop load) and **int8 dense (~7 GiB): 33 GiB** (recommend 30–32). A fixed 40 GiB arena is **not** safe here: 40 + 7 dense + 6 reserve leaves only ~11 GiB for the OS/desktop.

## 1. What nemo-engine does today (residency sets are NOT used)

- `src/core/arena.cpp:116-121` — the arena is one `posix_memalign` block (anonymous host RAM; pages commit on first write). Size = slots × 3,342,336 B. 24 GiB = 7710 slots; 28 GiB = 8995 slots.
- `src/core/backend_metal.mm:159-171` — `register_region()` wraps a region in `[dev newBufferWithBytesNoCopy:… options:MTLResourceStorageModeShared deallocator:nil]` (same for dense.bin's mmap). A region larger than `maxBufferLength` (38.88 GiB) is silently skipped (`if (rl > dev_.maxBufferLength) return;`).
- `src/core/backend_metal.mm:189-213` — `make_resident()` does **not** use `MTLResidencySet`. It commits one tiny command buffer per region that dispatches `vec_add` with the buffer bound (`AddParams p{0}` — "the kernel only bounds-checks; binding the buffer is the point") and waits. That is the current first-use/warm mechanism; `REPORT-prefill-batch.md` quotes 400–660 ms for the 24 GiB arena at load.
- `REPORT-prefill-batch.md` (line 314) names an `MTLResidencySet` "(macOS 15+) that pins the arena's residency for the process lifetime" as the next candidate for the layer-7 first-touch stall and the decode stall under memory pressure. That is the hypothesis this spike tested.
- `src/main.cpp:630-646` — current budget guards: warn >85% of RAM; warn >60% of RAM for the Metal GPU-bound set (`dense + arena + kv + ix + gdp`), citing the 28 GiB collapse. No clamp, no residency-set code anywhere in `src/`.

## 2. API availability and the exact call sequence that compiles here

SDK headers (`$(xcrun --show-sdk-path)/System/Library/Frameworks/Metal.framework/Versions/A/Headers/`):

- `MTLResidencySet.h` — `API_AVAILABLE(macos(15.0), ios(18.0))`; `MTLResidencySetDescriptor {label, initialCapacity}`; protocol `MTLResidencySet`: `requestResidency`, `endResidency`, `addAllocation:`, `addAllocations:count:`, `removeAllocation(s)`, `removeAllAllocations`, `commit`, `allocatedSize`, `allocationCount`, `allAllocations`, `containsAllocation:`.
- `MTLDevice.h:1325-1330` — `- (nullable id<MTLResidencySet>) newResidencySetWithDescriptor:(MTLResidencySetDescriptor *)desc error:(NSError *__nullable*)error`.
- `MTLCommandQueue.h:61-84` — `addResidencySet:`, `addResidencySets:count:`, `removeResidencySet(s)` ("resident during execution of all the command buffers within the queue").
- `MTLCommandBuffer.h:450-455` — `useResidencySets:count:` ("resident during execution of the command buffer").

Device answers (`devprops` output):

```
name                            Apple M5 Max
hasUnifiedMemory                yes
recommendedMaxWorkingSetSize     55662788608 (51.84 GiB)
maxBufferLength                  41747087360 (38.88 GiB)
supportsFamily(Apple9)          yes
newResidencySetWithDescriptor    OK
residency set create/commit/request/end: OK
OS                              Version 27.2.1 (Build 26B131)
hw.memsize                       68719476736 (64 GiB)
vm.swapusage at start            total 3072 MiB, used 1822 MiB
```

Exact sequence that compiles and was exercised (all buffers are `newBufferWithBytesNoCopy` over `posix_memalign(16384, bytes)` memory, `MTLResourceStorageModeShared` — the same object type `register_region()` makes):

```objc
#include <Metal/Metal.h>
id<MTLDevice>        dev = MTLCreateSystemDefaultDevice();
id<MTLCommandQueue>  q   = [dev newCommandQueue];

MTLResidencySetDescriptor* d = [[MTLResidencySetDescriptor alloc] init];
d.label           = @"nemo-arena-probe";
d.initialCapacity = 28;
NSError* err = nil;
id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:d error:&err];   // nil + err on failure

void* p = nullptr;
posix_memalign(&p, 16384, bytes);                                           // page-aligned host RAM
id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:p length:bytes
                                            options:MTLResourceStorageModeShared
                                        deallocator:nil];

[rs addAllocation:buf];
[rs commit];                 // 65-105 ms for a fresh 4 GiB chunk; 190-245 ms for 12-14 GiB
[rs requestResidency];       // asynchronous: acted on 0.1-0.8 s later (poll wired)
// optional per-use forms (both compile):
//   [q addResidencySet:rs];                                  // resident while CBs on q run
//   id<MTLResidencySet> one[1] = {rs}; [cb useResidencySets:one count:1];

// teardown (empty the set, then free the memory):
[rs endResidency];
[rs removeAllAllocations];
[rs commit];
// [q removeResidencySet:rs] if addResidencySet: was used
```

Compile line (no extra link flags needed):
`clang++ -std=c++17 -O2 -fobjc-arc -framework Metal -framework Foundation -o residency_probe residency_probe.mm`

Notes measured about the API:
- `requestResidency` on a set of no-copy *shared* buffers **does** populate and wire them (`wire_count` +4.0 GiB per 4 GiB chunk). It is **asynchronous**: a 4 GiB chunk's wiring appeared 0.1–0.8 s after the call (polled `host_statistics64`; the `wired_after_req` sample immediately after the call is often still baseline). `commit`/`requestResidency` return 0 ms when the set is already resident and the chunk is added while resident; first commit of a fresh chunk costs 65–105 ms for 4 GiB (190–245 ms for a 12–14 GiB chunk).
- The set keeps working for >1 s of GPU idle (24 GiB: wired 28.12 → 28.12 after 1 s idle) but not for 5 s (see §4.3).
- Attaching the set to the queue (`addResidencySet:`) is not needed for the populate effect (qset=0 gave the same results); it is documented as residency *during* command-buffer execution, i.e. not a persistent pin either.

## 3. Probe

`residency_probe.mm` (built: `residency_probe`):
- allocates cumulative arena chunks of 4 GiB (first step of a series is one big chunk), `posix_memalign` + `newBufferWithBytesNoCopy` shared, like the arena;
- optional fixed "dense" chunk (`--dense GiB`), warmed first, in the set too;
- mode `set`: `addAllocation → commit → requestResidency` per chunk, then polls until `wired` grows ≥ 90% of the chunk (max 4 s). Mode `noset`: no residency set at all;
- at each step: (1) warm sweep — one dispatch reading the whole new chunk (`float4` accumulate, 65536 threads) = first-touch cost; (2) measured slice — 2 GiB spread proportionally across all chunks, best of 3 command buffers — the number reported as GB/s;
- samples `host_statistics64` (16 KiB pages): `free`, `inactive`, `speculative`, `active`, `wire_count`, `compressor_page_count`, `swapouts`, `pageouts`, plus `vm.swapusage`; `avail = free + inactive + speculative`;
- optional phases: `--idle S` (hold, sleep S, re-measure slice) and `--press G` (hold, fault in G GiB of plain host memory via memset, re-measure slice);
- guards: own-allocation cap 42 GiB; stops before a chunk if `avail < chunk + 2 GiB` or any foreign process with "nemo" in its name has RSS > 800 MB; stops if swapouts grew > 200 MiB in a step; teardown = endResidency/removeAll/commit then free everything, sleep 5 (8 with press) then print `vm_stat` again.
- `--steps` are arena GiB (cumulative); dense is extra. `--dense 13.7` was used (see caveat: dense.bin is 12.72 GiB).

Scheduling/courtesy: other agents were running real-weight `nemo bench` runs back-to-back on the box throughout (lock held continuously for 20+ minutes; RSS up to 25 GB). Every probe run was executed holding the repo's own serialization mutex (`.realrun.lockdir`, same protocol as `tools/realrun_lock.sh` — my `run_locked.sh` polls the same atomic mkdir at 100 ms instead of 3 s). Lock hold per run was 8–16 s; the lockdir was removed on exit (verified none left). Nothing else in `~/nemo-engine` was written. The probe ran only in gaps, so all numbers below are "quiet box" numbers: baseline used ≈ 17.3 GiB (desktop + two Claude children + Hermes), i.e. `avail` 46–52 GiB at start. This is NOT the 24–27 GiB baseline of the REPORT-arena collapse runs.

Active probe time: 48.5 s for the four main runs (8.6 + 9.3 + 15.2 + 15.4 s), plus ~40 s of controls/smokes. Under the 3-minute cap.

## 4. Numbers

`GB/s` = decimal, `bytes read / 1e9 / seconds`; slice = best of 3 passes over 2 GiB spread over all chunks. `avail` = free+inactive+speculative in GiB (my sum from `host_statistics64`). `swap` = `vm.swapusage` used/total in GiB. `wired` = `vm_stat` "Pages wired down". All runs: `alloc_ok=true` for every step, `swap_used` stayed 1.72–1.80 of 3.00 GiB, `swapout_delta` 0 MB at every step, `compressor` 2.5–4.0 GiB flat.

### 4.1 Arena only (dense = 0)

set run baseline: free 29.17 + inactive 23.12 + spec 0.03 = **avail 52.33** (inactive includes ~23 GiB page cache left by other agents' benches); wired 3.90; comp 3.52.
noset run baseline: free 35.27 + inactive 11.04 + spec 0.46 = **avail 46.77**; wired 2.76; comp 2.47.

| arena GiB | alloc | set: slice GB/s | set: avail left | noset: slice GB/s | noset: avail left | set: warm GB/s | noset: warm GB/s |
|---:|:--:|---:|---:|---:|---:|---:|---:|
| 12 | ok | 468 | 40.2 | 527 | 34.2 | 389 | 54 |
| 16 | ok | 505 | 36.2 | 527 | 30.0 | 454 | 56 |
| 20 | ok | 469 | 32.1 | 523 | 26.1 | 355 | 56 |
| 24 | ok | 523 | 28.1 | 517 | 22.1 | 348 | 55 |
| 28 | ok | 513 | 24.1 | 505 | 18.2 | 361 | 56 |
| 32 | ok | 439 | 20.1 | 522 | 14.1 | 458 | 54 |
| 36 | ok | 529 | 16.1 | 535 | 10.4 | 376 | 31 |

Wired followed the allocation in both modes (e.g. 28.1 / 27.6 at 24 GiB; 40.1 / 40.3 at 36 GiB over baselines 3.9/2.8). No cliff: flat 440–535 GB/s all the way to 36 GiB in both modes. `warm` on the `set` side is fast because `requestResidency` already populated the chunk; on the `noset` side `warm` is the faulting sweep (≈55 GB/s; 31 GB/s for the last chunk when avail was down to 10.4 GiB).

### 4.2 Dense 13.7 GiB + arena (the engine's GPU-bound set)

set baseline: **avail 46.27**; wired 3.97; comp 3.15.
noset baseline: **avail 46.72**; wired 3.96; comp 3.94.
Dense warm pass: set 452.5 GB/s after `requestResidency` (req 244 ms + settle), noset 55.5 GB/s.

| arena GiB | total GiB | alloc | set: slice GB/s | set: avail left | noset: slice GB/s | noset: avail left | set: warm GB/s | noset: warm GB/s |
|---:|---:|:--:|---:|---:|---:|---:|---:|---:|
| 12 | 25.7 | ok | 526 | 20.4 | 524 | 20.9 | 469 | 59 |
| 16 | 29.7 | ok | 528 | 16.4 | 455 | 16.8 | 450 | 58 |
| 20 | 33.7 | ok | 536 | 12.4 | 530 | 12.9 | 451 | 58 |
| 24 | 37.7 | ok | 525 | 9.3 | 525 | 8.8 | 401 | 30 |
| 28 | 41.7 | ok | 543 | 7.2 | 512 | 6.6 | 480 | 21 |

At 41.7 GiB total: wired 46.06 (set) / 46.31 (noset) over ~4 baseline; free 0.5 / 0.4 GiB but inactive 6.7 / 6.1 so `avail` 7.2 / 6.6; compressor 3.14 / 4.01 (flat); swap 1.72; swapouts 0; pageouts 0 (set) / 23 pages (noset, 0.36 MB). Bandwidth still ~510–540 GB/s: **no cliff at 41.7 GiB on a quiet box** — equivalent to arena 28 GiB with the probe's 13.7 GiB dense (≈ 29 GiB with the real 12.72 GiB dense.bin).

Single-buffer test (`bigbuf.mm`, posix_memalign ok at all sizes):
`36 GiB → newBufferWithBytesNoCopy ok; 38 GiB → ok; 39 GiB → nil; 40 GiB → nil; 42 GiB → nil`. Matches `maxBufferLength` 38.88 GiB.

### 4.3 The residency does not persist (idle and press controls)

Idle control (arena 24 GiB, set mode, no data touched in between):
- 1 s idle: wired 28.12 → 28.12 (held); slice reps [289, 440, 527].
- 5 s idle: wired **28.12 → 3.92**, active 8.6 → 27.4 (the same 24 GiB now sits in `active`); slice reps **[10.9, 367.8, 363.4]** — first 2 GiB pass ~180 ms of faults.
Same in noset (arena 24 GiB, 5 s idle): wired 28.13 → 4.06, active → 32.2; reps [13.2, 442.2, 501.9].
Same at 8 GiB (set, 5 s idle): wired 12.09 → 3.99, active → 16.0; reps [32.7, 422.7, 496.5]. → it is time-of-GPU-idle based, not size or pressure based.

Host-pressure phase (`--press 6`: hold 41.7 GiB, memset 6 GiB of anonymous pages, 2 s settle, re-measure):

| mode | press | post-press slice GB/s (reps) | wired before → after | active after | comp before → after | avail after | swapout MB |
|---|---:|---|---|---:|---|---:|---:|
| set | 6 GiB, 387 ms | 513.8 (7.2, 435.8, 513.8) | 46.06 → 13.19 | 39.5 | 3.14 → 3.13 | 7.25 | 0 |
| noset | 6 GiB, 824 ms | 521.7 (7.4, 452.1, 521.7) | 46.31 → 4.48 | 47.4 | 4.01 → 3.91 | 7.30 | 0 |

Both modes: identically slow first pass after the press (7 GB/s), then full speed; compressor and swap untouched (the 6 GiB found room in `inactive`/page-cache). **No protection difference from the residency set**, and no swap pressure either (this was not deep enough to reproduce the collapse; see gaps).

## 5. Interpretation

- The Metal-level limits are far away: 51.84 GiB recommended working set, 38.88 GiB single buffer (only bites above 38 GiB per buffer). Up to 41.7 GiB total GPU-bound (28 GiB arena + 13.7 dense) allocates, wires and reads at 440–543 GB/s when the box has ~46 GiB reclaimable at start.
- `MTLResidencySet` gives the engine nothing it does not already have with `make_resident()`'s `vec_add` touch: `requestResidency` populates/wires out-of-band (so first touch is fast), exactly like the touch pass, at a comparable cost (~0.5–0.8 s per 4 GiB; REPORT-prefill-batch quotes 400–660 ms for the 24 GiB arena touch). It does not pin: after ~1–5 s of GPU idleness `wire_count` returns to baseline in **both** modes and pages become `active`; the first pass after that faults at 7–13 GB/s. Under a 6 GiB host press, set and no-set behave identically. If the engine's arena is being evicted under load, that is the VM reclaiming `active` pages; a residency set does not prevent it (measured), so it cannot move the 24→26 GiB cliff.
- The cliff is headroom: `REPORT-arena.md` ran 26–32 GiB arenas while ~24–27 GiB of other things (4 agents, Discord, Hermes, benches) were resident → the GPU-bound set (38–46 GiB) plus that baseline exceeded 64 GiB, the VM compressed/evicted the arena and dense pages, and every step faulted them back (RSS below arena-in-use, 2.7/4 GB swap). Our identical-footprint probe on a quiet box (baseline 17.3 GiB, 46.7 avail) simply had 7.2 GiB left and stayed at 543 GB/s. Same GPU-bound set, different headroom, different outcome → the constraint is total RAM headroom, not Metal and not residency.

## 6. Recommendation (rule the engine can enforce at startup)

Replace the fixed budget + warning-only with a clamp computed from measured memory headroom:

```
# after dense is loaded and warmed, before the arena is allocated/touched:
avail      = (free_count + inactive_count + speculative_count) * page_size   # host_statistics64, 16 KiB pages
planned    = kv_bytes + ix_bytes + gdp_bytes                                  # from cfg, at the requested --ctx
headroom   = avail - planned - RESERVE            # RESERVE = 6 GiB
arena_budget = clamp(requested_arena_bytes, 8 GiB, headroom)
if arena_budget < requested: warn "arena clamped from X to Y (avail A, planned P, reserve R)"
if arena_budget < 16 GiB:  warn "arena holds < 2 layers worth of experts: expect constant misses"
```

Why 6 GiB reserve: the probe stayed at 440–543 GB/s with 6.6–7.2 GiB of `avail` left at the peak total (41.7 GiB); `REPORT-arena.md` collapsed at effectively no headroom. 6 GiB leaves margin for the desktop's compressor growth; 8 GiB would be the conservative setting.

Resulting concrete budgets on this 64 GB M5 Max, quiet (avail at load ≈ 46.7 GiB, baseline used ≈ 17.3 GiB):

| dense | avail after dense | rule (avail − planned − 6 GiB) | measured OK up to | recommended default |
|---|---:|---:|---:|---|
| bf16 12.72 GiB (dense.bin today) | ~34.0 GiB | **27 GiB** | 29 GiB arena (41.7 GiB total probe) | **24 GiB** as today; 26 GiB on a quiet box; the rule permits up to 27 |
| int8 ~7 GiB (in progress) | ~39.7 GiB | **33 GiB** | equivalent total footprint (41.7 GiB) | **30–32 GiB** |

- **A fixed 40 GiB arena is not safe on this Mac**: 40 (arena) + 7 (int8 dense) + 6 (reserve) = 53 GiB, leaving ~11 GiB for the OS/desktop/agents — below the 17.3 GiB quiet baseline, let alone a loaded one. It only fits if `avail` at startup is ≥ 46.5 GiB after dense, i.e. the user closes everything else. Let the clamp decide rather than hard-coding 40.
- The rule self-adapts to the loaded case: with the collapse runs' ~24–27 GiB baseline, bf16 dense leaves avail ≈ 24–27 → rule gives 17–20 GiB arena (and with int8 dense ≈ 23–26 GiB), which is the honest answer for a loaded box.
- **If the arena can exceed 38.88 GiB, it must be split into several MTLBuffers** (a single 39 GiB `newBufferWithBytesNoCopy` returns nil; 36 and 38 GiB work; 4 GiB chunks measured fine up to 41.7 GiB total). `register_region()` already handles multiple regions; the arena is one `posix_memalign` block, so wrap it as N buffers over page-aligned slices (≤16 GiB each) and bind the buffer that contains the slot in `dispatch`. This is also the only path to any arena > 38.88 GiB.
- **MTLResidencySet: optional, not a budget strategy.** If the load-time `vec_add` touch is ever replaced, `addAllocation → commit → requestResidency` (no queue attachment needed; poll/wait ~0.5–0.8 s per 4 GiB before the first forward) gives the same first-use speed-up. Do not rely on it to hold the arena against pressure: measured same as no-set after 5 s idle and after a 6 GiB press. Keep `make_resident()` as is unless you want the async/out-of-band form.

## 7. Files (all under `~/.hermes/cache/scratch/residency-spike/`)

| file | what |
|---|---|
| `residency-probe`/`residency_probe.mm` | the probe (`--mode set|noset --dense G --steps a,b,c [--idle S] [--press G] [--qset 0|1] [--cbset 0|1] --out x.jsonl`) |
| `devprops.mm` / `devprops` | device limits + empty-residency-set API smoke test |
| `wired_test.mm` / `wired_test` | 4 GiB hold test: requestResidency wires (+4 GiB wired, −4 GiB free); memory returns a few s after process exit |
| `bigbuf.mm` / `bigbuf` | single no-copy buffer 36→42 GiB: 39+ return nil |
| `run_locked.sh` | takes `.realrun.lockdir` (repo's own protocol, 100 ms poll), runs the probe, removes it |
| `run_probe.sh` | earlier quiet-window gate variant (unused in the final runs) |
| `out_set_arena.jsonl`, `out_noset_arena.jsonl` | §4.1 |
| `out_set_dense2.jsonl`, `out_noset_dense2.jsonl` | §4.2 + pressure (§4.3) |
| `out_idle_test.jsonl` (set, qset=1), `out_idle_q0.jsonl` (qset=0), `out_idle_noset.jsonl`, `out_idle1.jsonl` (1 s), `out_idle8.jsonl` (8 GiB) | §4.3 idle controls |
| `out_set_dense.jsonl` | superseded first attempt (arena/dense accounting mixed); not used |
| `smoke_*.jsonl`, `hold.jsonl/hold.log` | plumbing validation |
| `residency-spike-report.md` | this report |

## 8. Gaps / caveats

- The box was busy with other agents' real-weight benches; every run held the `.realrun.lockdir` mutex (transient, removed). Nothing in `~/nemo-engine` was edited; the only directory created there was that lockdir, same as `tools/realrun_lock.sh` does.
- No run pushed headroom below 6.6 GiB `avail`, so the exact collapse threshold was not re-measured (cap 42 GiB + "don't thrash the daily Mac"). The claim "headroom, not Metal" rests on: 41.7 GiB fine at 7 GiB left (here) vs REPORT-arena's collapse at ≈40 GiB GPU-bound with ~24–27 GiB baseline use (swap 2.7/4 GB, RSS < arena bytes).
- Probe "dense" is 13.7 GiB of anonymous memory, not the file-backed 12.72 GiB `dense.bin` mmap; file-backed pages are cheaper for the VM to drop, so the probe is slightly conservative on size and ignores the clean-file eviction path. A residency-set test on the real `dense.bin` region (no-copy over file mmap) was not done.
- "wired" here is `vm_stat`'s `wire_count`; the exact mechanism by which it decays to `active` after a few seconds of GPU idleness (VM demotion vs driver releasing residency) was not isolated. Both modes behave identically, which is what matters for the verdict.
- Retention was tested over 1–5 s idle and one 6 GiB press, not over minutes or under a sustained 20+ GiB pressure load.
- No test of the 1M-context KV/indexer sizes (4.3 + ~1.1 GB) — they simply reduce `avail` and the same rule covers them.
- `noset` vs `set` slice numbers differ by ±5–15% run to run (GPU clock ramp after each requestResidency wait — the first command buffer after a ~0.6 s pause starts slower); the "warm" column shows the real systematic difference.
