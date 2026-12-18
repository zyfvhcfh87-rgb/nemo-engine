# REPORT: Lever 5 — prefill expert-union batching

Branch `prefill-batch` (worktree `nemo-engine-prefill`). Code commit b4c2d70, plus a follow-up
commit (residency ordering, this report). Real-weight numbers come from `tools/realrun_lock.sh ./build/nemo bench
--backend metal --mtp off --arena-mb 24576 --prompt 512 --tokens 16 --log-level debug --kernel-events off`
(batch F: `--tokens 32`).
Prefill and MoE stats are extracted with `tools/prefill_moe_stats.py <log.jsonl>`.

## Result

Headline pair (batch F, §3.4: one lock acquisition, base and new interleaved, identical flags):

| | baseline (8827cc3) | this branch | change |
|---|---|---|---|
| 512-token prefill, wall (3 runs each) | 15,588 / 17,340 / 19,525 ms | **9,763 / 7,050 / 6,720 ms** | median **−59 %** (17.3 → 7.05 s); −57 % vs the brief's 16,233 ms |
| prefill tok/s | 32.8 / 29.5 / 26.2 | 52.4 / 72.6 / 76.2 | ×2.5 (median) |
| moe layer p50 (prefill) | 27.5 / 26.8 / 27.1 ms | 17.6 / 16.3 / 16.3 ms | −40 % |
| moe layer **max** (the outlier) | 6,634 / 7,686 / 10,124 ms | 2,650 / 950 / **492** ms | ÷2.5 – ÷20; **≪ 1 s only in 1 of 3** (see §3.3, Gaps) |
| forward 1 (cold chunk) | 8,712 / 9,757 / 12,206 ms | 4,747 / 2,853 / 2,506 ms | −70 % (median) |
| steady forward (64-token chunk) | 899 – 1,208 ms | 529 – 850 ms | −40 % |
| init (load) | 3,385 / 3,747 / 4,291 ms | 4,910 / 5,048 / 4,823 ms | **+1.3 s** (residency moved to load, §2.5) |
| init + prefill | 19.0 / 21.1 / 23.8 s | 14.7 / 12.1 / 11.5 s | −43 % (median) |
| decode, 32 tokens after the 512 prefill | 25.58 / 26.04 / 15.69 tok/s | 10.67 / 25.41 / 24.27 tok/s | clean runs equal (p50 38 vs 38 ms/step); both builds show the same layer-7 stall in one run (§3.5) |
| real-weight `chat` reply (seed 1234, 48 tokens) | md5 285b2126… | md5 285b2126… (v5 and final binary) | **byte-identical** |
| run_metal.sh / run_orchestrator.sh (opt + ASan/UBSan) | — | 12/12 (139 checks) / 12/12 (193 checks) | golden transcripts bitwise |

Over all locked runs of the session (§3), new prefill measured 6.7 – 9.8 s and baseline 12.5 – 19.5 s.

The machine was shared with other worktrees' benches for the whole session, so absolute numbers drift by
±30 % between runs (the baseline alone spans 12.5 – 19.5 s). Comparisons below always pair runs
taken back-to-back under one lock acquisition.

## 1. Profile first: where did the 3.3 s go?

The brief assumed the outlier was the expert fetch of a cold chunk. It isn't. The new per-layer
`route_us` (wait for the router readback) and `io_us` (wait for the expert wave's reads)
fields split it apart. First build with waves only (v1), forward 1, layer 5: **route wait 2,287 ms,
IO wait 104 ms**. The router readback waits for the GPU to finish the layer's attention and dense
work, and on the first forward that wait absorbs:

1. **Cold page-in of `dense.bin`** (13.6 GB mmap). The first dense matmul of each layer faults its
   weights in from disk inside a GPU command buffer.
2. **Metal first-use residency of the huge no-copy buffers** (24 GB arena, dense mapping, KV, GDP
   state). The first command buffer that binds a region pays the driver's wiring/mapping of it.
   With `--kernel-events on`, forward 1's GPU kernel time is ~1.09 s out of 5.5 s wall; in a later
   run, layer 7's GPU work is ~18 ms inside a 720 ms router wait. The cost is driver/VM time, not
   kernels and not expert IO.

Steady state (forwards 2..8) is **GPU-bound in the dense projections**, not in expert IO:
per 64-token chunk, matmul_bf16 ~463 ms + matmul_fp8 ~470 ms + experts ~320 ms (live log).
`dense_matvec_*` re-reads and re-decodes every weight once per token. Per-layer IO wait in steady
state is p50 1.7 ms. That is why the scope grew beyond expert batching (§2.4, §2.5); every
addition is behind a CLI switch and ablated in §3.2.

## 2. Design

### 2.1 Arena waves (`src/core/arena.{hpp,cpp}`)

`wave_begin(layer, ids, ExpertWave&)` / `wave_finish(w, ptrs)` / `wave_abort(w)`:

* **Pass 1, hold the resident part of the union.** Ids already resident or in flight get
  `++waiters` and move to MRU (counted as hits / prefetch hits). A held slot cannot be evicted,
  so neither this wave's misses nor the look-ahead prefetch can push out experts the wave
  already counts on.
* **Pass 2, claim misses** in request order, taking free or evictable LRU slots. An id that finds no
  slot goes to `w.deferred` (`++exhausted`). Unknown or oversize ids go to `w.unknown`, and the
  caller throws.
* **Submit all reads after the lock is released, and wait on nothing.** Every miss of the union is in
  flight at once on the IO pool (io_threads 4). Previously misses were fetched in 64-expert
  batches with a wait between batches.
* `wave_finish` waits until no slot of the wave is `Loading`. If every read succeeded, it pins all
  slots and returns their pointers. Otherwise it pins nothing and drops the holds (failed slots are freed). An IO
  error surfaces as an exception from `moe_finish` (no partial pins, no leaked waiters).
  `wave_abort` (noexcept) drops holds on any exception path.

### 2.2 Wave sizing vs arena

A wave is exactly "the union minus what can't get a slot right now". Sizing is implicit and
bounded by the arena; the arena never grows.

* Real config: 24,576 MB / 3.34 MB per MXFP4 expert ≈ 7,358 slots. A prefill (layer, chunk)
  routes 64 × 10 = 640 (token, expert) pairs onto a union of **p50 113, max 327 unique experts**.
  Every one of the 224 prefill layer-chunks was **one wave** (`waves` = 1, `exhausted` = 0).
  The kernel pass runs over 113 experts instead of 640 per-call matvecs, a 5.7× cut in expert
  weight traffic.
* Small arenas: if the union exceeds the evictable slots, the deferred ids form the next wave.
  The current wave is computed, its pins go on `pins_` with the submit ticket, and `sync_all()` retires
  them; then the next `wave_begin` claims the freed slots. If a wave comes back empty (everything
  pinned or still `Loading` from look-ahead prefetch), the code retries once after
  `sync_all(); arena_->wait_idle()`, and otherwise throws "expert arena exhausted". The test
  arena of 6 slots defers 780 ids across waves and produces bitwise-identical logits (§4).
* Transient buffers are bounded by the chunk. The call tables (`calls/tok/wt`, ≤ 640 entries),
  span tables (≤ union) and the grouped-kernel tile and xy tables (≤ 640/8 + union tiles) use the
  existing staging allocator. The activations reuse the existing per-chunk h buffer (n × H).

### 2.3 One kernel pass per wave, order-preserving combine (`src/core/model.cpp: moe_finish`)

* **Canonical call layout:** calls are sorted by (expert id ascending, token). Each wave computes its
  slice in place, so `moe_combine` reads per-token outputs in the same order whatever the wave
  split is. Waves on, waves off, and 1 vs N waves are therefore bitwise identical (test §4c).
* **One `experts()` op per wave.** The look-ahead prefetch of layer N+1's predicted experts is issued
  after the current union is held (so it can't evict it) and before waiting on the wave's IO.
* **`mxfp4_matvec_f32_grouped`** (`kernels/mxfp4/mxfp4_kernels.metal`): consecutive calls on the
  same expert are tiled by ≤ 8. Each lane loads a weight word and scale once and accumulates into
  8 tokens' accumulators. Each call's accumulation sequence is the per-call kernel's
  (`acc += scale * dot_word(...)`, same lane stride, same `simd_sum`), so results are bitwise
  equal (test §4b). It is used when any expert serves > 1 call; otherwise the old batched kernel runs.
  The whole MoE is 3 dispatches: grouped w1, ffn_act, grouped w2.
* Synchronous mode (CPU, or `--expert-waves off`) runs the old path unchanged.

### 2.4 Token-tiled dense projections (outside MoE)

`dense_matmul_{bf16,f32,fp8}_t` (`kernels/backend/backend_kernels.metal`): for n > 1, a grid of
(rows/NSG, n/8). Each weight is loaded and decoded (BF16 → f32, FP8 dequant) once per 8 tokens
instead of once per token, with `acc[j] = fma(w, x[j][c], acc[j])` in the per-token kernel's order.
Results are bitwise equal (35/35 shapes, test §4a). Decode (n = 1) still uses the original kernel. This is the
largest single steady-state win (ablation §3.2). It is outside the brief's literal scope
("prefill MoE"), but the MoE layers' wall time *is* mostly their dense projections, and the
acceptance metric is prefill wall time. `--tiled-dense off` restores the old kernels.

### 2.5 Load-time residency (moves the outlier out of prefill)

* `NemoModel` construction starts **8 threads** that `madvise(WILLNEED)` and touch one byte per
  page of the `dense.bin` mapping (`--dense-warm-threads`, 0 = off). This overlaps with the rest of
  loading; `forward()` joins them as a safety net.
* At the end of `register_regions()`, **`Backend::make_resident()`** runs one tiny command buffer per
  registered region, largest first. Each one binds the buffer to a no-op dispatch so Metal pays its
  first-use residency at load. Timing per region is in the `init` event (`residency` object).
  Ordering: the residency pass starts **after** the dense warm-up is joined (§3.3).
* `--resident-at-load off --dense-warm-threads 0` restores the old lazy behaviour.
* Memory: nothing is allocated. The pass maps the same buffers the first forward would have mapped;
  RSS after load equals RSS after the old first forward.

### 2.6 Diagnostics

* moe layer events carry `union, calls, miss, waves, route_us, io_us`.
* The `init` event carries `residency{at_load, regions, us, largest, warm_threads, warm_us}`.
* The `exit` residency event carries dense warm-up time and the time `forward()` waited for it.
* `tools/prefill_moe_stats.py` prints init / prefill / decode, moe p50/p95/p99/max, per-forward wall,
  top moe layers and prefill arena counters.

## 3. Measurements

### 3.1 Build-up (one run each, chronological; the machine got noisier over the session)

| build | adds | init ms | prefill ms | tok/s | moe p50 / p99 / max ms | fwd 1 ms | steady fwd ms |
|---|---|---|---|---|---|---|---|
| baseline 8827cc3 | — | 3,303 | 12,455 | 41.1 | 27.8 / 152.9 / 3,621 | 5,713 | 893 – 1,094 |
| v1 | arena waves + grouped experts | 3,017 | 10,895 | 47.0 | 25.3 / 196.1 / 2,393 | 4,479 | 844 – 1,051 |
| v2 | + dense prefault (8 threads) | 2,725 | 10,315 | 49.6 | 24.8 / 209.8 / 1,390 | 4,123 | 857 – 902 |
| v3 | + load-time residency | 4,480 | 9,093 | 56.3 | 25.5 / 197.5 / 783 | 2,579 | 873 – 1,083 |
| **v4** | + token-tiled dense | 5,283 | **6,743** | **75.9** | 16.4 / 130.9 / **791** | 2,695 | 543 – 671 |
| v6 | arena residency overlapped with warm-up | 9,080 | 7,830 | 65.4 | 16.6 / 137.7 / 1,479 | 3,580 | 579 – 735 |
| v6 + kernel events | (same) | 8,646 | 6,882 | 74.4 | 16.0 / 142.2 / 841 | 3,004 | 529 – 638 |

### 3.2 Final A/B + ablations (batch C: one lock, back-to-back, identical flags)

`new` here is b4c2d70 plus an experimental arena prefault, which was later reverted (§3.3). It has the same
prefill kernels and wave logic as the final code.

| run | init ms | prefill ms | tok/s | moe p50 / p95 / p99 / max ms | fwd 1 ms | steady fwd ms |
|---|---|---|---|---|---|---|
| base_a | 5,641 | 15,627 | 32.8 | 26.8 / 109.6 / 360.0 / 6,368 | 8,772 | 891 – 1,250 |
| **new_a** | 9,071 | **7,273** | **70.4** | 16.0 / 70.9 / 119.9 / 1,085 | 3,254 | 532 – 711 |
| base_b | 7,197 | 19,382 | 26.4 | 26.6 / 108.6 / 160.3 / 10,749 | 12,933 | 875 – 1,077 |
| **new_b** | 9,480 | **7,305** | **70.1** | 15.9 / 68.4 / 141.0 / 1,066 | 3,135 | 546 – 717 |
| abl: load-time work off | 5,878 | 12,819 | 39.9 | 15.8 / 66.2 / 121.5 / 6,422 | 8,974 | 519 – 645 |
| abl: tiled dense off | 9,272 | 9,594 | 53.4 | 24.2 / 99.5 / 356.8 / 750 | 3,120 | 849 – 1,288 |
| abl: tiled + waves + grouped off | 9,257 | 10,717 | 47.8 | 28.7 / 111.5 / 201.8 / 1,389 | 3,798 | 893 – 1,192 |

Reading the ablations:

* **Load-time residency** removes the cold-start cost from prefill (fwd 1: 8.97 s → 3.25 s). It
  doesn't remove the cost from the process: init grows by roughly what fwd 1 loses (§3.6).
* **Tiled dense** is the steady-state win (steady fwd ~860 → ~550 ms).
* **Waves + grouped experts** are worth ~1.1 s per 512 tokens on their own (10.7 → 9.6 s with
  tiling off). Per chunk they turn 640 per-call expert matvecs into ~113 grouped expert reads
  and remove the 64-expert batch waits. moe p50 drops 28.7 → 24.2 ms before tiling.

Wave counters, new_a prefill (224 layer-chunks): union p50 113 / max 327; calls 640; waves 1;
exhausted 0; misses 1,905 total (1,098 in forward 1). Forward 1 route wait sum is 1,576 ms; steady state
route wait p50 is 11.8 ms and IO wait p50 1.7 ms. Prefill arena: hits 28,157, prefetch hits
5,186, io_errors 0.

### 3.3 Residency ordering and the residual first-forward wait

Forward 1 still has one slow MoE layer (layer id 7 = block 4: 1,085 ms in new_a, of which 1,048 ms
is route wait; kernels ~18 ms). That route wait covers the forward's **first expert dispatch**
(block 3, layer id 5) — the first command buffer that touches the arena. Two attempts to remove it:

* **Arena residency overlapped with the dense warm-up** (v6 / b4c2d70). This did not help (layer 7 still
  ~0.7 – 1.5 s), and the overlapped pass saved no residency time (batch D below).
* **Arena prefault** (one byte per 16 KB page of the 24 GB arena, 4 threads, at load). This did not
  remove layer 7's wait (1,085 ms). It committed the whole 24 GB arena up front on this 64 GB machine (RSS 20.9 GB
  from step 1 instead of growing). In the paired decode run the first decode steps were 65–144 ms
  instead of 43–65 ms. **Reverted** (patch kept outside the tree).

Final code uses the v4 ordering: join the dense warm-up, then make every region resident
largest first. Batch D (one lock, interleaved; a heavily loaded period with 3.6 GB of swap in use)
compared the two orderings:

| run | ordering | init ms | prefill ms | moe max ms | fwd 1 ms | residency: arena / dense |
|---|---|---|---|---|---|---|
| seq_a | warm-up, then all | 8,491 | 7,556 | 1,516 | 3,479 | 655 / 2,378 ms |
| ovl_a | arena overlapped | 8,468 | **45,060** | **34,006** | 40,104 | 657 / 2,392 ms |
| base_a | (baseline) | 5,181 | 13,310 | 4,160 | 6,660 | — |
| seq_b | warm-up, then all | 7,459 | 8,972 | 1,808 | 3,815 | 524 / 2,340 ms |
| ovl_b | arena overlapped | 7,799 | 7,433 | 1,018 | 3,267 | 619 / 2,100 ms |

Neither ordering wins. Within batch D the residency pass cost the same under both (arena 524 – 657 ms,
dense 2.1 – 2.4 s). ovl_a's 34 s stall was the same layer-7 wait at its most extreme, and one run
can't attribute it to the ordering. The pass's cost tracks machine state: in the quieter batch F the
sequential pass took **1.80 – 1.94 s in total** (arena 406 – 425 ms, dense 1,350 – 1,419 ms). The
sequential ordering is kept because it is simpler and gives the same result.

The size of the layer-7 wait varies with machine memory state rather than with the build
(baseline: the same first-forward cost lands at layer 5 and is 4 – 10× larger). See §3.5 for the decode
counterpart.

### 3.4 Batch F: headline A/B and decode after a 512-token prefill

512 prompt, 32 tokens, base and new interleaved under one lock. Before each run the machine had
3.5 – 3.7 GB swap in use, 4.2 – 5.3 GB wired and 34 – 38 GB free.

| run | init ms | prefill ms | moe p50 / p99 / max ms | fwd 1 ms | decode tok/s | decode ms/step p50 / max | steps > 200 ms |
|---|---|---|---|---|---|---|---|
| base_1 | 3,385 | 15,588 | 27.5 / 155.1 / 6,634 | 8,712 | 25.58 | 38 / 46 | 0 |
| new_1 | 4,910 | 9,763 | 17.6 / 265.4 / 2,650 | 4,747 | 10.67 | 48 / 347 | 5 |
| base_2 | 3,747 | 17,340 | 26.8 / 385.1 / 7,686 | 9,757 | 26.04 | 38 / 46 | 0 |
| new_2 | 5,048 | 7,050 | 16.3 / 229.1 / 950 | 2,853 | 25.41 | 38 / 52 | 0 |
| new_3 | 4,823 | 6,720 | 16.3 / 206.6 / 492 | 2,506 | 24.27 | 39 / 77 | 0 |
| base_3 | 4,291 | 19,525 | 27.1 / 347.8 / 10,124 | 12,206 | 15.69 | 39 / 411 | 2 |

### 3.5 Decode: unchanged; a shared layer-7 stall

* **The n = 1 kernels are unchanged.** Tiling needs n > 1, and grouping needs an expert serving > 1 call. In decode the wave path
  degenerates to one wave of ≤ 10 ids, the same IO and pins as before.
* **Clean runs are identical**: 38 ms/step p50 for both builds (batch F). 64/64 benches
  (prompt 64): batch C 22.58 base vs 18.47 new (the latter with the since-reverted arena prefault);
  batch D 23.52 base vs 21.07 / 23.65 new; batch A 20.70 base vs 21.95 new. Chat decode (batch A, 48
  tokens) was 23.60 base vs 24.57 new.
* **The layer-7 stall.** In some runs, both builds have early decode steps of 340 – 500 ms. Every one is
  the wait at layer id 7 (the step's first expert command buffer), with no IO. It hit new_1,
  seq_a, seq_b and ovl_b (batch D) **and base_3**. ~300 – 400 ms matches the cost of re-wiring the 24 GB arena
  buffer (its residency pass at load takes 400 – 660 ms). The likely cause is the driver dropping the arena's
  residency under external memory/GPU pressure (other worktrees run unlocked GPU test suites and CPU benches).
  It is not caused by this branch, but it is the main remaining decode-latency hazard (Gaps).
* **First decode step after a fresh 64-token prefill** is ~55 ms slower (116 – 144 vs 62 – 65 ms),
  spread over many layers. Prefill now uses the tiled and grouped kernels, so the n = 1 kernels'
  first use moves into decode step 1. This is a one-time cost.

### 3.6 Where the cold-start cost went

| | init | prefill | init + prefill |
|---|---|---|---|
| base_a / base_b | 5.6 / 7.2 s | 15.6 / 19.4 s | 21.3 / 26.6 s |
| new_a / new_b | 9.1 / 9.5 s | 7.3 / 7.3 s | 16.3 / 16.8 s |
| new, load-time work off | 5.9 s | 12.8 s | 18.7 s |

The 64/64 decode runs show the same shift: the single 64-token chunk prefill went from 9.4 / 12.5 s to 2.6 / 3.1 s.

## 4. Equivalence and tests

* **Real-weight chat** (`tools/realrun_lock.sh ./build/nemo chat --mtp off --arena-mb 24576
  --max-tokens 48 --seed 1234`, 137-token prompt): baseline and new replies are byte-identical
  (md5 `285b2126e8e89a150a832e1d79a35c92`). Chat prefill went 9,314 → 3,854 ms. Re-run with the **final binary** (batch E): md5
  `285b2126…` again, prefill 3,729 ms.
* **`tests/test_metal_equiv.cpp: test_prefill_batching`** (new):
  * (a) tiled dense vs per-token kernels: bitwise, 35/35 shapes (bf16/f32/fp8, n = 2..67, ragged
    tiles).
  * (b) grouped experts vs the batched kernel: bitwise, group sizes 1, 3, 8, 9, 17, 2; 3 dispatches.
  * (c) model logits bitwise across: 48-slot arena; 6-slot arena with io_threads 2 (780 ids
    deferred, multi-wave); waves off; everything off. All are teacher-forced on the CPU transcript.
    Prefill logits vs CPU are < kTolE2E, argmax 7/7. The decode-step Metal-vs-CPU drift (6.1e-2 on
    this trajectory) is the pre-existing bf16-flip chaos of REPORT-batching §6. It is bitwise
    identical on baseline and new builds, so it is reported, not asserted.
  * (d) `make_resident` covers ≥ the arena on Metal and is empty on CPU.
* **`tests/test_router_arena.cpp`** (new): wave parallelism (gated reader: every miss is in
  flight before any wait; superset re-wave), holds survive pressure from the union, exhaustion with
  2 pinned of 5 slots → 2 waves, errors (unknown, oversize, EOF IO error frees slots, abort,
  double-begin logic_error).
* **`tests/test_diag.py`**: moe layer events carry the wave fields (and only moe events do).
  `test_chat_mtp`/`test_bench_schema` now pass `--mtp auto` explicitly; they had failed since ed8a277
  flipped the default to off, and fail identically on 8827cc3.

Test output (final tree, after the residency-ordering change; logs in `build/prefill_runs/final_*.log`):

```
tests/run_metal.sh all          opt: 12/12 tests passed, 139 checks, 0 failed
                                san: 12/12 tests passed, 139 checks, 0 failed
  [PASS] prefill batching: tiled dense, grouped experts, arena waves, residency     669.8 ms
    tiled dense matmul (8 tok / weight read) vs per-token kernel: 35/35 cases bitwise (bf16/f32/fp8 x3 scales, n in {1,2,7,8,9,17,64}); vs cpu 2.1e-05
    grouped experts: 40 calls in 6 experts (groups 1..17, tile 8) -> 3 dispatches; == batched per-call kernel bitwise yes; vs cpu 1.3e-05
    model (90-tok prompt, chunk 64, + 6 decode): logits bitwise equal across arena 48 slots / 6 slots
      (async IO, 780 ids deferred to later waves) / waves off / waves+tiled+grouped off: yes
    lockstep model (both backends per op, CPU result kept) logits == CPU model: yes (bitwise); 4465 op calls
    metal chunk 1 == metal chunk 64: yes (every logit, bitwise)
tests/run_orchestrator.sh all   opt: 12/12 tests passed, 193 checks, 0 failed
                                san: 12/12 tests passed, 193 checks, 0 failed   (golden transcripts bitwise)
tests/run_diag.sh all           opt: 11/11 tests passed, 514 checks; san: 6/6 tests passed, 175 checks
make test-router                21/21 tests passed, 226 checks (incl. 4 new wave tests); test-router-san 21/21
```

Earlier in the session (same code apart from the residency ordering): kvsam 18/18 (opt + san),
test-gdp 38/38, kernels/mxfp4 14/14, kernels/dsa 55/55.

## 5. Gaps and caveats

* **The outlier is reduced, not eliminated.** Measured max moe layer: 492 – 2,650 ms on the final code
  (6 runs), against 4,160 – 10,749 ms for the baseline in the same batches. The acceptance criterion
  "moe prefill max ≪ 1 s" is **met in only some runs**. What remains is the first command buffer that
  touches the 24 GB arena (layer id 7's route wait). It is driver/VM time: GPU kernels ~18 ms, no expert IO. It survived an arena
  residency pass, an overlapped residency pass and a full arena prefault, and it scales with machine
  memory state. Next candidates: an `MTLResidencySet` (macOS 15+) that pins the arena's residency for the
  process lifetime (this would also fix the decode stall below), or a smaller arena on a 64 GB machine
  (Lever 4's territory).
* **The layer-7 decode stall** (§3.5) affects both builds under memory pressure: 300 – 500 ms steps, up to
  5 per run. It comes from the same mechanism and has the same candidate fix.
* **Init is longer**: +1.3 s in batch F, +2 – 4 s in noisier batches. That cost used to sit in the first
  forward. Init + prefill still improves 43 % (batch F median), but a process that loads and never
  prefills pays more. `--resident-at-load off
  --dense-warm-threads 0` restores the old behaviour.
* **Tiled dense goes beyond MoE scope.** It affects every n > 1 matmul (prefill, MTP verify). It is bitwise
  equal and switchable, but it should be reviewed as its own lever when merging with other branches.
* **Next-chunk union prefetch was not implemented.** The measurement says it wouldn't pay: steady-state
  IO wait is p50 1.7 ms per layer against a ~20 ms layer. The existing per-layer look-ahead
  prefetch already hides it.
* **Decode ≥ 23 tok/s**: met by both builds in clean runs (batch F: base 25.6 / 26.0, new 25.4 / 24.3
  tok/s; p50 38 ms/step each). Runs hit by the layer-7 stall drop to 10 – 16 tok/s on either build.
* **Noise.** Absolute numbers vary by ±30 % across the session. Use the paired tables, not
  cross-table comparisons.
* **Merge risk.** `moe_finish`, `register_regions` and the Metal `experts()`/`matmul()` dispatch
  are also touched by other levers.

## Files

* `src/core/arena.{hpp,cpp}`: `ExpertWave`, `wave_begin/finish/abort`, `ArenaStats::waves`.
* `src/core/model.{hpp,cpp}`: wave path in `moe_finish`, `MoeWaveInfo` observer hook, dense
  warm-up threads, load-time residency, `EngineConfig::{expert_waves, warm_threads,
  resident_at_load}`.
* `src/core/backend.hpp`, `src/core/backend_metal.mm`: `make_resident`, the grouped expert path,
  tiled dense dispatch, `BackendOptions::{group_experts, tile_dense}`.
* `kernels/mxfp4/mxfp4_kernels.metal`: `mxfp4_matvec_f32_grouped`.
  `kernels/backend/backend_kernels.metal`: `dense_matmul_*_t`.
* `src/diag/{tracer,log}.{hpp,cpp}`, `src/main.cpp`: wave fields, residency in init/exit,
  CLI switches.
* Tests: `tests/test_router_arena.cpp`, `tests/test_metal_equiv.cpp`, `tests/test_diag.py`.
* Tool: `tools/prefill_moe_stats.py`.
