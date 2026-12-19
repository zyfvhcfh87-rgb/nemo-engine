# REPORT — perf2-budget-exact: exact, conservative arena / staging accounting

Branch `perf2-budget-exact` (base `9de2161`). Synthetic only: no real weights were opened or run, port 6366 was
not touched, and nothing outside this worktree and `~/.hermes/cache/scratch/nemo-perf2/impl/budget-exact/` was
modified. No CLI flag or `model.advanced.*` key was added or changed (`--arena-mb auto` existed already; only its
resolution moved into the engine), so the §4 advanced paragraph order is unchanged. Greedy and bitwise output are
unchanged: the two scratch moves below run the same kernels on a different buffer.

## 1. Prefill staging: what really accumulates

### How Metal staging works (`backend_metal.mm`, `stage()` / `wait()`)

* The shared staging buffer starts at 4 MiB. When a request does not fit, the full buffer is **retired** (queued work
  still references it) and a new one is allocated. It has the same capacity, or double when a single request is
  larger. Retired buffers are freed and `stage_used_` is reset **only in `wait()` when the GPU is idle**
  (`inflight_.empty() && !cb_`).
* Deferred prefill encodes a whole chunk and waits once, in `sync_all()` at the end of the forward. The router's
  `sync_to` waits are not idle points, so **everything staged during one forward accumulates**.

### The finding

Two per-layer scratch arrays were staged, and so accumulated for the whole chunk at **any** ctx:

| term | per call | real model, chunk 64 | chunk 256 |
|---|---|---|---|
| GDP mixer scratch (6 planes) | N × 18 528 floats × 4 B, × 32 GDP layers | 152 MB | 607 MB |
| MoE expert hidden `h` | N·top_k × 4096 × 4 B, × 28 MoE layers | 294 MB | 1.17 GB |

That is about 445 MB per chunk-64 forward (1.8 GB at chunk 256), and it does not depend on ctx. The old rule
`8 × chunk × ctx × 4 B` therefore **under-counted** at short context (0.0625 GiB at 32K/chunk 64) and
**over-counted** at long context (2 GiB at 1M/chunk 64, 8 GiB at 1M/chunk 256). The DSA scores, which the old rule
modelled, had already moved to a 64 MiB-capped private buffer.

### The fix (bitwise-neutral)

Both arrays now live in private reusable buffers grown with `grow_private`, the same pattern as `dsa_scores_`:

* `gdp_scr_`: the 6 planes at 256-aligned offsets.
* `exp_h_`: via `expert_hidden()`; the per-call path uses stride al256(H × 4).

The kernels, arguments and dispatch order are unchanged. `ScratchStats` gains `gdp_scratch`, `expert_h`,
`stage_demand_peak` and `stage_req_max`.

### The bound (`prefill_staging_bound(StagingShape)`, `model.cpp`)

```
D        = per-forward staged demand (small vectors, metadata, router/top-k rows …; all al256)
readout  = logits_rows × vocab × 4 B        (logits_rows defaults to chunk: eval/probe worst case; serve = 1)
shared   = 2·D + 2·pow2_cap(max(D, readout), 4 MiB)     // live + retired buffers, doubling from 4 MiB
private  = Σ over {GDP planes, expert hidden, DSA scores, DSA top-k, MQA split-K partials, MMA partials}
           of capacity + capacity/2 (growth transient: old buffer alive while the new one is allocated)
             DSA scores = max(min(N × ld × 4, cap 64 MiB), ld × 4)
             top-k state 1 MiB; MQA partials ≤ 32 MiB passes; MMA partials N × 64 KiB (16 MiB minimum)
margin   = 32 MiB
total    = shared + private + margin
```

`released_staging_shape(chunk, ctx)` fills the real model's shape: gdp_row 18 528, 8 DSA layers (HQ 16, HD 256,
top-k 2048, indexer), 28 MoE layers × top-10 × 4096, vocab 262 144, and `BackendOptions{}` split keys / scores cap.
At load the engine uses `NemoModel::staging_shape()` (the live params, scheduler and backend options).

| chunk | 32K | 128K | 256K | 512K | 1M | old 1M |
|---|---|---|---|---|---|---|
| 64 (default) | 0.271 GiB | 0.306 | 0.353 | 0.353 | **0.353** (378 724 352 B) | 2 GiB |
| 128 | 0.446 | 0.516 | 0.516 | 0.516 | 0.516 (554 483 712 B) | 4 GiB |
| 256 | 0.797 | 0.844 | 0.844 | 0.844 | 0.844 (906 002 432 B) | 8 GiB |

Above 128K the bound stays flat because the scores buffer reaches its 64 MiB cap. A serve-style prefill
(1 logits row) is 0.236 GiB at chunk 64; the clamp uses the eval worst case.

### Measured: before / after (synthetic Metal model, `test_staging_bound`)

| shape | staged demand before | after | bound (D + readout) | stage peak before | after | bound |
|---|---|---|---|---|---|---|
| chunk 16, ctx 1024 | 2.94 MiB | 0.23 MiB | 0.59 MiB | 4.00 MiB | 4.00 MiB | 8.93 MiB |
| chunk 64, ctx 1024 | 11.67 MiB | 0.86 MiB | 1.52 MiB | **12.00 MiB (over)** | 4.00 MiB | 10.05 MiB |
| chunk 64, ctx 8192 | 11.67 MiB | 0.86 MiB | 1.52 MiB | 12.00 MiB | 4.00 MiB | 10.05 MiB |
| serve-style (1 row) | 11 448 KiB | 376 KiB | 1 056 KiB | 12.00 MiB | 4.00 MiB | 10.05 MiB |

The "before" column comes from a temporary build of the old staged scratch; it has since been restored. Staged
demand fell 13.6× and the old build already broke the new bound. After the change every private term is within its
bound. Example: DSA scores 2.00 / 3.00 MiB at 5000 keys; GDP 1/1, experts 1/1, MQA 0/3, MMA 0/16 MiB.

The test runs these shapes (scores cap 64 MiB and 8 KiB, ctx 1024/8192): prefill, then a decode step, then reset +
`forward` with all logits. Each run asserts that every `ScratchStats` term ≤ its bound term.

## 2. Planned caches: one set everywhere

`planned` is now the same number in `auto`, the legacy clamp and the extended clamp, and it equals what the engine
allocates:

```
planned = slots × ctx × (KV 4 224 + indexer 1 056 B)
        + slots × ctx × 660 B            MTP rows, only when the MTP caches are allocated (spec ≠ off)
        + GDP store                      31 653 888 B per slot
                                         + the prefix-bank slot (spec auto)
                                         + prefix_checkpoints states per slot (spec off)
```

Live check against the logs: 512K/1 slot = 2 831 548 416 B and 1M = 5 599 789 056 B, the same as the live
`planned_bytes`.

### `auto`, now resolved by the engine at load

`EngineConfig::arena_auto` is set by `--arena-mb auto` / `model.arena_mb = "auto"`. The request is 24 GiB, and after
the planned set and GPU dense set are known the engine computes:

```
auto_arena_bytes(ram, dense_gpu, planned, staging)
    = clamp(floor_GiB(0.60 × ram − dense_gpu − planned − staging), 8, 24) GiB     (24 GiB if ram is unknown)
```

* `ram` comes from `sysctl hw.memsize`; tests inject it with `auto_ram_bytes`.
* `dense_gpu` comes from `dense_gpu_plan_bytes()`, which mirrors `register_regions`: merged live ranges when int8
  without `dense_check`, else the whole mapping, plus wmem + qmem. This replaces the dense.bin size the server used
  before (12.7 GiB).
* The result then goes through the unchanged **legacy** clamp (avail − planned − staging − 6 GiB, floor 8 GiB).
  It is never over 24 GiB and never takes the extended path.

The server's `auto_arena_mb()` is removed (`core.cpp` now sets the policy and a 24 GiB request). auto-max, its 38 GiB
cap and the reserve are untouched.

### New auto values (64 GB, int8 dense ≈ 4.8e9 B, chunk 64)

| slots | spec | 256K | 512K | 1M |
|---|---|---|---|---|
| 1 | off | 24 | 24 | 24 |
| 1 | auto | 24 | 24 | 24 |
| 2 | off | 24 | 24 | 23 |
| 2 | auto | 24 | 24 | 21 (22 if the measured dense set is ≤ 4.5e9 B) |

The old values were 1 slot 24 / 22 / 19 and 2 slots 22 / 19 / 13 GiB.

Other cases:

* 2 slots, spec off, 8 checkpoints per slot, 1M: 22 GiB.
* bf16 dense (≈ 14.8 GiB GPU set in the GUI mirror): 20 GiB at 512K, 18 GiB at 1M (1 slot, spec off).
* Small machines: a 32 GB Mac gets 13 GiB at 128K and 9 GiB at 1M; a 24 GB Mac gets the 8 GiB floor.

Extended clamp: only `planned` (now including checkpoints and bank) and `staging` changed. The heavy 1M case in
`test_arena_automax` now resolves to 24 GiB instead of 23 because the staging term is smaller.

## 3. GUI mirror

`MemoryEstimator.swift` has the new constants (5 280 / 660 B per token, 31 653 888 B per GDP slot) and
`StagingBound.bytes(chunk:ctx:logitsRows:)`, a byte-exact mirror of the C++ bound. Its tests assert the C++ test
constants.

`kvReserved(ctx:spec:)`, `gdpReserved(spec:checkpoints:)`, `autoArenaMB(...dense:lmHead:spec:checkpoints:chunk:)`
and `estimate(...)` take the configured dense, lm_head, spec and `prefix_checkpoints`. The §4 table in
`design-gui-app.md` reads as follows:

| Preset | KV | auto | planned set |
|---|---|---|---|
| 8K | 0.04 GiB | 24 | 28.6 GiB (44.6 %) |
| 32K | 0.16 GiB | 24 | 28.7 GiB |
| 128K | 0.64 GiB | 24 | 29.2 GiB |
| 256K | 1.29 GiB | 24 | 29.8 GiB |
| 512K | 2.58 GiB | 24 | 31.1 GiB |
| 1M | 5.16 GiB | 24 | 33.7 GiB (52.6 %) |

The validation limits and messages are unchanged. The amber case moved to smaller machines (40 GB at 1M), and the
red manual-arena case at 1M now needs bf16 (68.8 %). `Config.swift` and `EngineArgs.swift` are unchanged.

`init` / summary JSON gains:

* `init.arena.budget_dense_bytes`, `auto_ram_bytes`, `staging_bound{shared_demand, readout, shared, gdp, experts,
  dsa_scores, dsa_topk, mqa, mma, margin, total}`.
* `arena_budget.dense_bytes`, `ram_bytes`; `budget_policy` = `auto`.
* `gpu_memory.scratch_private_bytes`, `stage_demand_peak_bytes`.

## 4. Tests run (all synthetic)

| suite | result |
|---|---|
| `make -f tests/diag.mk nemo -j6` (compile only) | exit 0, no warnings |
| `tests/run_metal.sh all` (opt + ASan/UBSan `test_metal_equiv`) | opt 32/32 tests, 397 checks, 0 failed; san 32/32, 397 checks, 0 failed |
| `tests/run_serve.sh opt` (test_serve units incl. `arena_automax` + test_serve.py on the diag_synth CPU model) | test_serve 40 tests, 1 832 checks, 0 failed; test_serve.py 26 tests, 445 checks, 0 failed |
| `tests/run_serve.sh san` (ASan + UBSan) | test_serve 40 tests, 1 832 checks, 0 failed; test_serve.py 26 tests, 445 checks, 0 failed |
| `cd gui && swift test` | 131 tests, 0 failures (1 pre-existing skip) |

The new and changed checks are:

* `test_metal_equiv` "staging bound" (57 checks) and "arena limits" (staging and dense now from the live model).
* `test_serve` `arena_automax`:
  * exact `StagingBound` bytes for chunk 64/128/256 at 128K–1M;
  * the `auto_arena_bytes` table;
  * auto resolved at load on the CPU backend with `auto_ram_bytes = 1 GiB` (8 GiB floor, lazy arena);
  * one planned set with MTP, bank and checkpoints;
  * the CLI `--arena-mb auto`.
* `MemoryEstimatorTests` (table, constants against the `model.cpp` source, staging mirror, auto rule, GPU-bound)
  and `ValidationTests`.

`test_router_arena` constants are unchanged.

## 5. Parent real-weight verification (parent-run only)

Run on the parent's real setup with the usual lock. These steps are not run here.

1. Start the server with the default config (1M, `arena_mb = auto`, int8, spec off). In the `init` event check:
   * `arena.budget_policy == "auto"`;
   * `arena.auto_ram_bytes == 68719476736`;
   * `arena.budget_dense_bytes` ≈ 4.5–4.8e9;
   * `arena.staging_bound.total == 378724352`;
   * `arena.planned_bytes == 5599789056`;
   * the arena is **24 GiB** (was 19), with no clamp reason unless other apps hold memory.
2. Repeat at 512K (expect 24 GiB, was 22) and with spec `auto` at 1M (24 GiB, planned 6 323 503 104).
3. After a long prefill (≥ 256K), the exit summary's `gpu_memory.staging_peak_bytes + scratch_private_bytes` must be
   ≤ `planned_staging_bytes` (0.353 GiB at chunk 64).
4. Greedy hash on the standard prompt must equal the pre-branch hash, since the change is bitwise-neutral.

Decision rule:

* (1)–(4) hold and decode/prefill stay within noise of the 19 GiB run: keep the change.
* Planned or staging differ from the expected bytes: report the numbers. The GUI constants are then wrong, not the
  engine, which uses its own measured values.
* Decode collapses on a 24 GiB 1M arena while other apps are open: that is the known load-time-only clamp risk (below).
  Lower `arena_mb` manually.

## 6. Risks / notes

* **The auto arena is larger at long context** (24 instead of 19 GiB at 1M). The 60 % rule still holds with the real
  GPU dense set (33.7 GiB planned = 52.6 %). The earlier 19 GiB came from counting dense.bin, which int8 runs never
  read on the GPU.
* **The legacy clamp now subtracts planned + staging, MTP included.** Under memory pressure, legacy loads with spec
  on clamp slightly earlier than before (by the MTP rows, ≤ 0.65 GiB at 1M, plus 0.35 GiB of staging).
* **bf16 auto can be lower than before** (18 instead of 19 GiB at 1M): the bf16 GPU set (mapping + FP8 copies + head)
  is larger than dense.bin alone.
* `auto_arena_mb()` was removed from `src/server/config.cpp`. Its only callers were the server core and tests.
* The staging bound covers the eval worst case (all logits rows). Serve-only users are over-reserved by ≈ 0.12 GiB at
  chunk 64.
