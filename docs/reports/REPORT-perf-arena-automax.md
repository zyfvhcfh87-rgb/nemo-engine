# perf-arena-automax — opt-in `auto-max` arena, extended budget clamp, 38 GiB guard, wired/ceiling diagnostics

Branch `perf-arena-automax` (base `09ed57e`). This implements §3–§6 of the read-only memory analysis
(`~/.hermes/cache/scratch/nemo-perf/memory/REPORT.md`, "48 GB GPU-bound budget"). Every check here is synthetic.
No real weights were loaded and no `nemo` real-weight run was made. The parent runs the real-weight A/B (§5).

## 1. What changed

### Policy (unchanged default)

- `model.arena_mb: "auto"` (server/GUI default) and the CLI default (`--arena-mb 24576`) are byte-identical to `09ed57e`. They still use
  `auto_arena_mb` (60 % rule, ≤ 24 GiB) and the legacy `clamp_arena_budget` (6 GiB reserve, 8 GiB floor). The source strings
  that the GUI tests assert are untouched.
- **New, opt-in:** `arena_mb: "auto-max"` (`--arena-mb auto-max`) plus `model.memory_target_gb` (0 = off, else 8..1024 GiB of
  arena + planned caches) and `model.memory_reserve_gb` (4..16, default 6). The CLI flags are `--memory-target-gb` and `--memory-reserve-gb`.
- Manual `arena_mb` is now 8192..38912 MiB in the config, CLI and GUI. A value above 38912 is rejected with a message that names Metal's single-buffer
  `maxBufferLength` (38.88 GiB; 39 GiB is refused). `--ctx` above 1,048,576 is rejected in the common parser.
- An **extended** load is `auto-max` or any request above 24 GiB. It uses the new no-floor clamp:
  ```
  avail    = free + inactive + speculative           (sampled after dense warm + dead-page drop)
  planned  = KV + indexer + GDP + MTP caches          (MTP only when spec is on, see below)
  staging  = 8 × chunk × ctx × 4 B                    (n_indexer prefill scores, Metal only; conservative, current code)
  headroom = avail − planned − staging − reserve
  request  = auto-max: min(38 GiB, target − planned) if target > 0 else 38 GiB;  manual: arena_mb
  arena    = min(request, 38 GiB, floor_GiB(headroom))
  arena < 2 GiB → load fails with a clear error;  arena < 8 GiB → loud warning
  ```
  The clamp reasons are `max_buffer`, `headroom`, `target_below_planned`, `headroom_below_min` and `request_below_min`.
- **MTP caches are no longer allocated when spec is off.** `EngineConfig::mtp_caches` defaults to `true` for library callers and tests.
  The host sets it to `false` for `--spec off` (or no `--spec` with `--mtp off`) unless `--mtp-probe` is given. This saves 660 B/token
  (0.32 / 0.64 GiB at 512K / 1M). `mtp_forward`/`mtp_append` throw a `logic_error` if they are called without caches.
  `mtp_truncate` is a no-op without caches and `mtp_len` returns 0.

### Files (file:line on the branch)

| area | file:line | change |
|---|---|---|
| constants + pure math | `src/core/model.hpp:95-131` | `kArenaLegacyMaxBytes`, `kArenaMaxBytes`/`kArenaMaxMB` (38 GiB / 38912), `kArenaExtMinBytes` (2 GiB), `kArenaExtWarnBytes` (8 GiB), `kMaxCtxTokens`; `prefill_staging_bytes`, `auto_max_request_bytes`, `ArenaExtClamp`, `clamp_arena_budget_ext` |
| impl | `src/core/model.cpp:55-100` | the three functions above |
| config | `src/core/model.hpp:247-255`, `:340-350` | `EngineConfig::{arena_auto_max, memory_target_gb, memory_reserve_bytes, mtp_caches}`; `ArenaBudgetInfo::{extended, policy, target_bytes, staging_bytes, mtp_bytes, headroom_bytes, reason}` |
| budget block | `src/core/model.cpp:927` (MTP gate), `:945-1010` (extended flag `:949`, fail message `:997`) | legacy branch unchanged; extended branch, plus the < 2 GiB load failure with all terms in the message |
| arena bind guard | `src/core/model.cpp:1250-1262` (message `:1258`) | after registration, if `!be_->bound_in_place(arena)` → wait for restore, then throw ("could not be bound as one GPU buffer … use at most 38912 MiB"). Before this change the oversized arena was silently skipped and every expert read degraded to staged copies |
| GPU dense bytes | `src/core/model.cpp:1167` | `gpu_dense_bytes()` = dequant GPU bytes + wmem + qmem (int8 ≈ 3.5 GiB, not dense.bin 12.72 GiB) |
| MTP no-cache guards | `src/core/model.cpp:2130-2145`, `:2236` | see Policy above |
| backend API | `src/core/backend.hpp:183-200` | `mem_limits()` (maxBufferLength, recommendedMaxWorkingSetSize), `bound_in_place()`, `unbound_regions()`, `staging_info()` (bytes + peak) |
| Metal | `src/core/backend_metal.mm:225,243,251-262,1434` | records unbound regions (too large or `newBufferWithBytesNoCopy` nil); overrides the four virtuals; staging peak tracking |
| tracer | `src/diag/tracer.hpp` | `TimedBackend` forwards the four new virtuals |
| host | `src/app/engine_host.cpp:56-71,170-180` | `--arena-mb auto-max`, `--memory-target-gb`, `--memory-reserve-gb`, range checks (arena ≤ 38912, ctx ≤ 1M, target, reserve) |
| host | `src/app/engine_host.cpp:278-320` | `wired_limit_mb()` (sysctl read only, never written), `gpu_memory()`, `gpu_memory_json` |
| host | `src/app/engine_host.cpp:639-644` | `cfg.arena_auto_max/memory_target_gb/memory_reserve_bytes/mtp_caches` |
| host diagnostics | `src/app/engine_host.cpp:775-790` (init), `:850-925` (guards) | `init.arena` adds budget_policy/extended/target/staging/mtp/headroom/clamp_reason; new top-level `init.gpu_memory`; summary `arena_budget` + `gpu_memory`. The 60 % guard now uses GPU-bound bytes (actual GPU dense) and runs on legacy loads only. Extended loads emit an `arena_budget` info event, a < 8 GiB warning, a recommended-working-set warning, a wired-limit warning, and a clamp warning that names staging and says "close apps or lower ctx" |
| server config | `src/server/config.cpp:20,66-70,280-313`, emitter, `parse_serve_args` | `"auto-max"`, `memory_target_gb`, `memory_reserve_gb`, range 8192..38912, help text. `auto_arena_mb` is untouched |
| server status | `src/server/core.hpp`, `src/server/core.cpp:430-440,876-887` | `/admin/status.memory` adds arena_policy, arena_requested, arena_clamp_reason, avail_at_load, headroom_at_load, staging_planned, gpu_dense, gpu_bound, recommended_working_set, max_buffer_length, wired_limit_mb |
| GUI model | `gui/Sources/NemoKit/Config.swift` | `ArenaSetting.autoMax` ("auto-max"), `memoryTargetGB`, `memoryReserveGB` |
| GUI estimator | `gui/Sources/NemoKit/MemoryEstimator.swift` | arena max 38912; dense depends on `model.dense` (int8 4.8 GB vs bf16 dense.bin) when a quant is given (nil keeps legacy table numbers); staging term; auto-max request; GPU-bound vs working-set ceiling (0.81 × RAM before load); `ceilingHint` with the `sudo sysctl iogpu.wired_limit_mb=49152` text only when GPU-bound > ceiling |
| GUI validation/UI | `Validation.swift`, `EngineArgs.swift`, `AdminClient.swift`, `AppModel.swift`, `Views/Model.swift` | arena errors (38.88 GiB message), target/reserve errors, ceiling-hint warning; new flags in the flag table; status decoding of the new memory fields; arena picker (auto / auto-max / manual) with target/reserve steppers and a GPU-bound line |
| docs | `docs/serve-api.md` ("Arena memory policy" + config/status tables), `docs/design-gui-app.md` (config row + auto-max paragraph) | |
| tests | `tests/test_serve.cpp:3559` (`test_arena_automax`), `tests/test_router_arena.cpp:1397` (`test_arena_snapshot_large_slot_counts`), `tests/test_metal_equiv.cpp:3025` (`test_arena_limits`), GUI `ValidationTests`/`MemoryEstimatorTests`/`ConfigTests` | see §2 |

Not implemented, by design:
- The split-buffer arena (> 38 GiB). It was ruled out.
- The reusable indexer-scores scratch (REPORT §6 #7). The clamp keeps the conservative `8 × chunk × ctx × 4` staging, which is correct for today's code and safe. Once the fix lands it can drop to `chunk × ctx × 4` (1M/chunk 64: 2 GiB → 256 MiB).
- The engine side of `idle.on_memory_pressure`. It is documented as a follow-up, because unloading safely needs a snapshot/unload path in the server idle loop and pressure sampling. That carries more risk than this change should take on. The GUI's critical-pressure unload is still the safety net.

## 2. Tests (all synthetic, run on this branch)

| suite | result |
|---|---|
| `make -f tests/diag.mk nemo` (compile only, `-Werror`) | OK |
| `make test-router` | 30/30 tests, 12,783 checks, 0 failed (new: snapshot arithmetic and save/restore at 12,207 slots, truncating restore to 7,067 keeps MRU; 64-byte slots only, ≈ 0.8 MB) |
| `tests/run_serve.sh all` | `test_serve` 27 tests / 1,361 checks, 0 failed (opt + ASan/UBSan); `test_serve.py` 24 tests / 365 checks, 0 failed (opt + san); `fuzz_serve` san ok, leaks ok |
| `test_serve arena_automax` (new, 70 checks) | legacy clamp byte cases; staging formula; auto_max_request; ext clamp at the REPORT §5.2 points (avail 49.2/44.2/37.2 GiB → 38/34/27/23); low/fail/unsampled/max_buffer; config parse/emit/round trip; argv; rejections (38913, ctx > 1M, target 5, reserve 2); synthetic `NemoModel`: target_below_planned fail, headroom_below_min fail, auto-max 2 GiB success with `mtp_caches=false`, MTP step throws; default config keeps MTP caches; Engine spec off → no MTP caches, summary has `gpu_memory` and policy manual |
| `tests/run_metal.sh all` | 26/26 tests, 280 checks, 0 failed (opt + san). New `test_arena_limits`: `mem_limits` nonzero, bound_in_place on a 4-page mmap, unaligned region not counted, CPU always bound, legacy Metal arena bound, extended auto-max 2 GiB with staging == `prefill_staging_bytes(n_indexer, 8, 256)`, mtp_bytes 0, prefill works |
| `tests/run_orchestrator.sh all` | 21/21 tests, 324 checks, 0 failed (opt + san) |
| `tests/run_diag.sh all` | `test_diag` opt 13/13 tests / 647 checks, san `--quick` 8/8 / 282 checks, 0 failed (synthetic diag models in `build/diag`) |
| `swift test --package-path gui` | 130 tests, 0 failures, 1 skipped (pre-existing keychain test that needs `NEMO_TEST_KEYCHAIN=1`) |

The largest allocation in any test is the 2 GiB synthetic auto-max arena (`kArenaExtMinBytes`). Nothing approaches 36 GiB.

## 3. Budget table and expected gains (from REPORT §5.2; int8 dense, chunk 64)

These are the auto-max outputs with **this branch's** conservative staging. B is the memory other apps hold:

| B (other apps) | avail after dense | 512K ctx arena | 1M ctx arena |
|---|---:|---:|---:|
| quiet 10 GiB | ≈ 49.2 | 38 (capped) | 35 |
| typical 15 GiB | ≈ 44.2 | 34–35 | 30 |
| heavy 22 GiB | ≈ 37.2 | 27–28 | 23 |

`memory_target_gb = 48` only changes the request. On a 64 GB machine the clamp answers 23–38 GiB, never 48.

| arena GiB | slots | expert-id coverage | snapshot file | restore @15 GB/s |
|---:|---:|---:|---:|---:|
| 24 (default) | 7,710 | 51.9 % | 123,456 B | ~1.7 s |
| 30 | 9,637 | 64.9 % | 154,288 B | 2.1 s |
| 32 | 10,280 | 69.2 % | 164,576 B | 2.3 s |
| 36 | 11,565 | 77.9 % | 185,136 B | 2.6 s |
| 38 | 12,207 | 82.2 % | 195,408 B | 2.7 s |

What to expect from a bigger arena:
- **Short benches will not get faster.** At 24 GiB, 64/64 runs already hit 92 % with 0 evictions, and 512/256 runs hit 98 %. Arena stalls are 7.9 ms of 41 ms (64/64 cold) and 2.4 ms of 40 ms (512/256).
- **Long, multi-turn and agent sessions should gain.** These are sessions whose distinct-expert working set exceeds 24 GiB: evictions and reads per step should fall. First-touch misses still remain.
- **The structural gains are memory and safety, not speed.** Spec off saves 0.64 GiB of MTP caches at 1M. Oversized arenas now fail loudly instead of falling back silently to staged copies.

## 4. Recommended default

- **Keep `arena_mb: "auto"` (≤ 24 GiB) as the default for the server, GUI and CLI.** `auto-max` stays opt-in for quiet machines and long sessions.
- Keep the reserve default at 6 GiB in the engine (it matches the probe, which worked with 7.2 GiB free). The GUI could later preset 7–8 GiB for desktop users (open question 2).
- Leave `iogpu.wired_limit_mb` at 0. It already gives a 51.84 GiB working-set ceiling, which is above every safe budget.

## 5. Parent real-weight verification (through `tools/realrun_lock.sh`, quiet machine, live server stopped)

1. **Preconditions (read-only):** run `ps -axo pid,rss,comm | grep -i nemo` (expect no serve/bench) and confirm there is no `.realrun.lockdir` holder. Record `sysctl iogpu.wired_limit_mb hw.memsize`, `vm_stat`, `memory_pressure -Q`, `sysctl vm.swapusage`. Build the branch on a clean tree.
2. **Arena A/B, quiet machine:** `nemo bench --backend metal --prompt 64 --tokens 64 --arena-mb N --log-level info --kernel-events off --mtp off` for N = 24576, 28672, 30720, 32768, 36864, 38912. For each run, record:
   - the `init.arena` budget fields (`budget_extended`, `clamp_reason`, `headroom_bytes`, `staging_bytes`)
   - `init.gpu_memory` (`gpu_bound`, `recommended_working_set`, `unbound_regions` must be 0)
   - summary decode tok/s, hit/miss/evictions, footprint/RSS
   - swap and compressor deltas

   Then run 512/256 at 24 vs 32 vs 36 (evictions, read GB, p50).
3. **auto-max:** run `--arena-mb auto-max` at `--ctx 524288` and `--ctx 1048576` (1M: an 8-token prompt and 8 tokens). Check:
   - `arena_budget.policy = auto-max` with `reason` filled in
   - the arena matches §3 for the machine's load
   - no 60 % warning
   - `staging_bytes` is 2 GiB at 1M with chunk 64

   Also run `--slots 2 --ctx 262144`: planned should double and the clamp should follow.
4. **Desktop-loaded test:** repeat 24 GiB and auto-max (and a manual 30720) with typical desktop apps open, then with heavy ones. auto-max must clamp, with reason `headroom`. Manual 30720 under heavy load must show the clamp warning. Then open apps *after* the load and watch for the decode-collapse cliff (0.3 tok/s). This documents the remaining risk.
5. **Snapshot warm start:** run twice with `--arena-warm-file build/_mem_snap.bin` at 30/38 GiB. Expect a file of 154,288 / 195,408 B, a restore of about arena/15 GB/s, and no extra misses.
6. **Server/GUI:** load a scratch config with `"arena_mb": "auto-max"` on a scratch port. `/admin/status.memory` should show `arena_policy`, `arena_clamp_reason`, `gpu_bound`, `recommended_working_set` and `wired_limit_mb`. In the GUI, the Model tab picker should round-trip auto-max.
7. **Monitoring during every run:** sample `vm_stat 1` (pageouts and swapouts should stay ≈ 0) and `memory_pressure -Q`, and check `sysctl vm.swapusage` before and after. Acceptance:
   - no step > 99 ms without an explanation
   - 64/64 decode within noise of 24 GiB
   - swapout delta ≈ 0
   - at least ~6 GiB free at peak
   - footprint ≈ arena + 4.8 + touched KV + staging
8. **int8 readout stall regression:** if a step > 99 ms appears at a large arena, retry with `--lm-head bf16` (`REPORT-lmhead.md:375`).
9. **Recovery:** if the machine stalls, `kill -TERM` nemo from another shell (only nemo). Wait for teardown. If the sysctl was changed, run `sudo sysctl iogpu.wired_limit_mb=0`. Load next with `--arena-mb 24576 --no-arena-warm`. Delete the scratch snapshot if a restore looks wrong.

## 6. Risks

- **Collapse cliff.** Arenas above 24–26 GiB can collapse when other apps start after the load. The VM reclaims arena and dense pages, and decode drops to about 0.3 tok/s with unchanged hit counters. The load-time clamp cannot prevent this, and nothing unloads automatically on pressure yet: the GUI's critical-pressure unload is the only guard. This is the main reason auto-max stays opt-in.
- **`maxBufferLength`.** 38.88 GiB on this machine; other Macs may differ. The cap is enforced from the config. If an oversized or refused registration still happens (for example on a Mac with a smaller `maxBufferLength`), the load now fails with a message that names the device limit.
- **Staging is conservative.** At 1M with chunk 64 it reserves 2 GiB. If the reusable-scratch fix lands, update `prefill_staging_bytes` and the GUI estimator together.
- **`avail` is a snapshot at load time.** auto-max re-samples on every reload, so closing apps and then reloading gives a larger arena.
- **The `recommendedMaxWorkingSetSize` estimate.** Before a load, the GUI uses 0.81 × RAM. After a load it uses the engine's value. A Mac with a nonzero `iogpu.wired_limit_mb` will differ, and the engine warns about it.

## 7. Open questions

1. Is `memory_target_gb` worth keeping in the UI, or is `auto-max` plus a visible clamp reason enough? It is implemented with range 0 / 8..1024; REPORT §6 suggested 16..64.
2. Should the reserve default be 6 GiB (engine) or 7–8 GiB (GUI preset)?
3. Should the engine implement `idle.on_memory_pressure` (pressure sampling → snapshot + unload when idle and critical)?
4. Should `chunk` be lowered automatically when `chunk × ctx × 4` is large, or should the staging scratch fix land first?
5. The real hit-rate and speed curve at 26–38 GiB with int8 dense (from §5).
