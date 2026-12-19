# Engine-side memory-pressure guard (`idle.on_memory_pressure`) — perf2-pressure-guard

Branch `perf2-pressure-guard` (base `9de2161`). Synthetic tests only. No real weights were opened or run, and port
6366 was never used. The only `nemo` processes started were the existing synthetic test servers of
`tests/test_serve.py`, which load a `build/diag_synth` mini-model on an ephemeral port. The only host probes were
read-only: `sysctl kern.memorystatus_vm_pressure_level vm.swapusage` and `memory_pressure -Q`.

## TL;DR

- **What it does.** `nemo serve` now acts on `idle.on_memory_pressure` itself. Before this change the server only
  validated the key and then threw it away.
  - It samples only while the model is `ready` and nothing is active, queued or pending (load, unload or
    reset-cache).
  - Each sample reads `sysctl kern.memorystatus_vm_pressure_level` every 2 s.
  - **3 consecutive `critical` samples (≥ 4 s)** unload the idle model through the idle-unload path. The state
    becomes `unloaded` with reason `pressure`, and the log gets a `pressure_unload` event (warn level).
  - The unload saves the prefix cache when `model.advanced.prefix_persist` is on, releases the dev lock, and
    autoload reloads the model on the next request.
- **What never unloads.**
  - A single critical sample.
  - Any `warning` level.
  - Anything while a request runs or waits. A request that starts under critical pressure runs to completion and is
    logged once as `memory_pressure` `action: deferred`. The streak then restarts once the engine is idle.
- **When the key is `false`,** nothing is sampled and the engine thread's wait reduces to the previous code.
- **Diagnostics.** `/admin/status.idle.memory_pressure` is a new object (additive). It reports enabled, watching,
  level, available bytes, last check time, streak, sample/deferred/unload counts, and the last unload time.
  `docs/serve-api.md` §9 and §11 document it.
- **Tests.** For testing without real memory pressure, env `NEMO_TEST_MEM_PRESSURE` sets the level (a level name, or
  a file that is re-read on every sample) and `NEMO_TEST_MEM_PRESSURE_MS` sets the sampling period. C++ tests use
  an injectable probe, `Core::set_memory_probe`.
- **Test results:**

  | Suite | Result |
  |---|---|
  | `test_serve` opt / san | 42 tests, 0 failed |
  | `test_serve.py` opt / san | 27 tests, 0 failed |
  | `swift test` | 130 tests, 0 failed, 1 env-gated skip |

  Exact counts are in §5.
- **No new config key and no new flag.** `idle.on_memory_pressure` already existed with design default `true`. The
  GUI contract (`EngineArgs.swift` / `advancedConfigKeys`) is unchanged.
- **Hard gates kept:**
  - No real weights.
  - No live runs.
  - Nothing outside this worktree, except logs under `~/.hermes/cache/scratch/nemo-perf2/impl/pressure-guard/`.
  - Default behaviour changes only through the documented default of an existing key (§8, risk 1).

## 1. Premises checked

- **"config.cpp:411 stores it".** Not quite: it validated the key with a no-op setter
  (`boolean([](bool) {})`). The value survived only in the raw document that `GET /admin/config` echoes back.
  `ServeConfig` now has a real `on_memory_pressure` field. It is parsed, written back by `config_json` and copied
  in the live tier.
- **"Nothing unloads automatically on pressure; the GUI's critical-pressure unload is the only guard".** Correct.
  The GUI guard (`gui/Sources/NemoKit/Idle.swift` `MemoryPressurePolicy`, `AppModel.memoryPressureChanged`) is
  real. It unloads an idle model at once on the kernel's `.critical` dispatch event, through `POST /admin/unload`
  (reason `manual`, 60 s cooldown). It leaves two gaps, which the engine side closes:
  1. **Headless `nemo serve`** (no GUI) had no guard at all.
  2. **Critical pressure that outlasts a reload.** The kernel sends a dispatch event only when the level
     changes. If pressure is still critical when autoload brings the model back, the GUI never sees another event
     and keeps the model (its `pressureRecheck` only covers an unload that a running request deferred). The engine
     samples the level, so it unloads again once the model is idle.
- **sysctl semantics.** `kern.memorystatus_vm_pressure_level` returns dispatch levels: 1 normal, 2 warning,
  4 critical. Evidence: the read-only probe here gave 1 at 88 % free, and `tools/diag_summary.py` uses the same
  mapping.
- **`os_proc_available_memory()`** is iOS-only, so available bytes come from `host_statistics64`. The formula is
  `(free + inactive + speculative) × page size`, the same one the arena budget uses in `model.cpp`.

## 2. Behaviour

| Item | Value |
|---|---|
| Sampling period | `Core::kPressureSampleMs` = 2000 ms. The first sample is taken as soon as the engine becomes idle |
| Unload threshold | `Core::kPressureCriticalSamples` = 3 consecutive `critical` samples (≥ 4 s of sustained critical) |
| Eligibility (`pressure_watch_locked`) | key on, state `ready`, queue empty, no active job, no `want_load` / `want_unload` / `want_reset`, not stopping. This is the idle timer's rule |
| Streak reset | any non-critical sample; any engine action (job, load, unload, reset-cache, idle unload); a key change that makes the watch ineligible |
| Request start | one sample. If critical: `deferred` count + `memory_pressure` `action: deferred` log line (at most once per `kPressureDeferLogS` = 60 s). The request is never cancelled |
| Unload | Decided under the admission lock in `pressure_sample`, then `do_unload("pressure")`: the same path as the idle unload (snapshot rule, prefix persist trigger `pressure`, dev lock release, queued autoload requests reload) |
| Log | `memory_pressure` on every level change (`level`, `previous`, `action` `watch`\|`deferred`\|`unload`, `critical_samples`, `unload_after`, `avail_bytes`, `id`; warn level when critical). `pressure_unload` (warn) carries `level`, `samples`, `critical_s`, `interval_ms`, `idle_s`, `avail_bytes`, `unload_ms`, `snapshot`, `prefix`. The `listening` event gains `on_memory_pressure` |
| Unknown level (sysctl missing, non-Apple build) | never unloads |

Timer and watch share the engine thread's wait: `wait_until(min(idle deadline, next sample))`. If both are due at
once, the idle timer wins (reason `idle`).

## 3. Changes (file:line)

**Server**

- `src/server/core.hpp:26-36`: design comment.
- `src/server/core.hpp:59-75`:
  - the `MemPressure` enum (dispatch values);
  - the `MemSample` struct;
  - `mem_pressure_name`, `parse_mem_pressure`, `sample_host_memory`;
  - the `MemProbe` type.
- `src/server/core.hpp:175-182`: constants `kPressureSampleMs`, `kPressureCriticalSamples` and
  `kPressureDeferLogS`; the test hook `set_memory_probe`.
- `src/server/core.hpp:188-193`: the private helpers.
- `src/server/core.hpp:233-254`: `MemWatch` state (guarded by `mu_`) and the engine-thread-only log state.
- `src/server/core.cpp:43-90`: the sampler. It reads the sysctl level and `host_statistics64` available bytes
  (one cached `mach_host_self` port); the env override replaces the level.
- `src/server/core.cpp:173-191`: the constructor reads `NEMO_TEST_MEM_PRESSURE` and `NEMO_TEST_MEM_PRESSURE_MS`;
  `set_memory_probe`.
- `src/server/core.cpp:272-378`:
  - `pressure_watch_locked`
  - `pressure_deadline_locked`
  - `pressure_log`
  - `pressure_sample` (streak, unload decision under the lock)
  - `pressure_at_job`
- `src/server/core.cpp:819-838`: `do_unload` emits `pressure_unload` and counts unloads. The `idle_unload`
  payload is unchanged.
- `src/server/core.cpp:908-958`: engine loop. Adds the `kPressure` action and the combined wait; every action other
  than a sample resets the watch.
- `src/server/core.cpp:1036`: one sample at each request start.
- `src/server/core.cpp:1190-1205`: `/admin/status.idle.memory_pressure`.

**Config**

- `src/server/config.hpp:75`: `bool on_memory_pressure = true`.
- `src/server/config.cpp:411`: the key is parsed into the field. It was a no-op before.
- `src/server/config.cpp:542`: `config_json` writes it back.
- `src/server/config.cpp:599`: live-tier copy in `put_config`.
- `src/server/serve.cpp:1121`: `listening` event gets `on_memory_pressure`.

**Tests**

- `tests/test_serve.cpp:3535-3583`: every `CoreRig` gets a scripted probe. Defaults are level `normal` and a 25 ms
  period, so every existing Core test also runs the timer + watch wait. Members: atomics `mem_level`,
  `mem_pattern`, `mem_calls`.
- `tests/test_serve.cpp:3506` `Captured::pos`: ordering helper.
- `tests/test_serve.cpp:5174`: `test_pressure_unit`.
- `tests/test_serve.cpp:5239`: `test_core_pressure`.
- Both tests are registered in `main`.
- `tests/test_serve.py:58-61`: every test server pins `NEMO_TEST_MEM_PRESSURE=normal` with `setdefault`, so a
  real critical level on the test machine cannot unload servers under unrelated tests.
- `tests/test_serve.py:1375`: `t_pressure` (HTTP), registered in `alone`.

**GUI** (small; no contract change)

- `gui/Sources/NemoKit/ServerState.swift:122-123`: an `unloaded` reason of `pressure` reads "Idle — model unloaded
  under memory pressure (…)", the same wording as the GUI's own pressure unload.
- `gui/Sources/NemoEngineApp/AppModel.swift:652`: the "Model unloaded: memory pressure" notification also fires
  for the server's reason `pressure`.
- `gui/Sources/NemoKit/Config.swift:13-15`: comment updated.
- `gui/Tests/NemoKitTests/IdleTests.swift`: 2 new status-line assertions.
- `gui/Tests/NemoKitTests/ConfigTests.swift:113`: assertion message ("acts on it").

`EngineArgs.swift` `commonFlags` / `advancedConfigKeys` and `Config.swift` defaults/parse/emit are untouched. The key
already existed in the GUI (`idle.onMemoryPressure`, default true), and no flag was added.

**Docs**

- `docs/serve-api.md`:
  - §9: new "Memory pressure" bullet;
  - status example and `idle.memory_pressure` row;
  - reason `pressure`;
  - §11: `idle.on_memory_pressure` row, default `true`;
  - "Risk that remains" paragraph.
- `docs/design-gui-app.md` §3: "Memory pressure" bullet.
- The §4 settings table already listed `on_memory_pressure` (default true), and no advanced key changed, so the §4
  advanced paragraph is unchanged.

## 4. Thresholds rationale

- **2 s × 3 samples.** One sample cannot unload; a burst shorter than about 4 s (a link step, a browser spike)
  does not either. The kernel already applies its own hysteresis to level changes, so `critical` that lasts 4 s is
  real. The GUI's guard reacts at once; the engine is the backstop.
- **`warning` is only logged.** Same policy as the GUI (`threshold: .critical`).
- **Idle-only, never mid-request.** This is the brief's rule and the GUI's. A request that is already slow under
  pressure finishes; only the next one pays a reload.
- **Cost.** A sample is a `sysctlbyname`, a `host_statistics64` and a `host_page_size` call, a few µs. The engine
  thread wakes every 2 s only while ready and idle. Each request start adds one sample.

## 5. Tests (synthetic only): exact counts

All runs are on this branch's final code.

| Suite | Command | Result |
|---|---|---|
| Compile | `make -f tests/diag.mk nemo -j6` | ok, `-Werror`, no warnings |
| C++ unit, opt | `tests/run_serve.sh opt` → `build/test_serve` | **42 tests, 1891 checks, 0 failed** |
| HTTP, opt | same run → `tests/test_serve.py` | **27 tests, 476 checks, 0 failed** (49.6 s) |
| C++ unit, ASan + UBSan | `tests/run_serve.sh san` → `build/test_serve_san` | **42 tests, 1891 checks, 0 failed** |
| HTTP, ASan + UBSan | same run → `tests/test_serve.py` with `nemo_san` | **27 tests, 476 checks, 0 failed** (77.4 s) |
| Fuzz (ASan; servers use the real sysctl sampler) | `tests/run_fuzz.sh all` | unit fuzz 6000 cases ok (1 test, 4 checks, 0 failed); black-box `nemo_san serve` 792 cases / 20 s ok; `leaks`: 0 leaks |

Before the final edit, a first full run on the same code showed 1898 (opt) / 1897 (san) checks. That edit replaced
one `CHECK` per reset-cache iteration, which made the count depend on timing, with a single check. The baseline
`9de2161` had 40 tests (the two new ones bring it to 42) and 26 Python tests (`t_pressure` makes 27).
| GUI | `cd gui && swift test` | **130 tests, 0 failures, 1 skipped** (`testKeychainRoundTrip`, gated by `NEMO_TEST_KEYCHAIN=1`, pre-existing) |
| Orchestrator | not run | `tests/run_orchestrator.sh` compiles only `src/core` and the tokenizer; no file it builds changed |

New tests (all deterministic: scripted probe, or a level file rewritten atomically):

**`pressure_unit`** (C++)

- Level names and parsing.
- The real host sample is one of normal, warning or critical, and available bytes are > 64 MiB. This is a
  read-only sysctl; no value is asserted.
- Every override form: name, file, file with trailing words, empty file, missing file.
- Config:
  - default `true`;
  - parse;
  - `config_json` writes it back;
  - bad type → error;
  - `PUT` live tier (`applied`, not `needs_reload`);
  - a `PUT` without the key keeps it.

**`core_pressure`** (C++, Core on the synthetic model)

1. Status fields. `warning` sustained (10+ samples): no unload. A pattern of critical, critical, normal (15+
   samples, never 3 in a row): no unload. Then sustained critical:
   - unloaded after ≥ (K−1) periods;
   - reason `pressure`;
   - dev lock released;
   - tokenizer kept;
   - `pressure_unload` with `samples:3`, `avail_bytes`, `interval_ms:25`, `snapshot:off`, `prefix:off`.

   While unloaded, nothing is sampled. Autoload: the request loads (`trigger:request`, `waiting:1`) and the model
   stays with pressure normal.
2. A 150-token prefill (40 ms per forward) runs, critical is set, and a second request is queued.
   - While the first request runs, no sample is taken.
   - Both requests finish, `ok` and not cancelled.
   - The queued request logs `deferred`.
   - The unload comes after both `request` events (log order).
   - Status shows `deferred == 1`.
3. Key off: `mem_calls == 0` after a request plus 10 periods (nothing sampled at all). Status: `enabled:false`,
   `level:null`. No `memory_pressure` line. A live `PUT` turning it on → unloads.
4. Loading (`NEMO_TEST_LOAD_DELAY_MS=300`) under critical: nothing is sampled during the load. After the load,
   the model unloads. An autoloaded request under critical still answers, then a second `pressure_unload`.
5. Admin action: a reset-cache every 30 ms for 0.6 s at a 150 ms period keeps the model. Once the resets stop it
   unloads.
6. `prefix_persist` on: `pressure_unload` `prefix:saved`, `prefix_persist` `trigger:pressure`, the file exists;
   the autoload restores it (`restored:1`, `cached > 0`).

**`t_pressure`** (HTTP, real `nemo serve` binary on the synthetic model, level file, 100 ms period)

- Status object, `GET /admin/config` default `true`, `listening` event field.
- `warning` keeps the model; a critical blip of about 50 ms keeps it.
- A 1500-token stream plus a queued stream, both under critical: both complete with `[DONE]` and none is
  cancelled. Then the model unloads (reason `pressure`, dev lock released, `pressure_unload` fields, logged after
  the last `request` event, `deferred` logged).
- No sampling while unloaded. The next request autoloads and the model stays.
- `PUT` off: never sampled, stays `ready`. `PUT` on: unloads.
- Exit 0. The lifecycle lines appear on stdout.

Existing suites still pass with the watch active in every Core test (25 ms period, level normal): `core_idle`,
`core_cancel`, `prefix_core`, slots, the Python idle/autoload/lazy/dev-lock/sigterm tests.

## 6. Expected real-weight effect

- **Steady state does not change:** tok/s, the decode path and bitwise/greedy identity are the same. The only
  per-request addition is one host sample (a few µs) before prefill.
- **What changes is the collapse case.** Take auto-max 30–38 GiB on a shared 64 GiB Mac. Other apps grow after
  the load and the kernel reports critical. Today a headless server keeps the arena, the VM pages it out, and the
  next request decodes at about 0.3 tok/s. After this change:
  - the idle model unloads within about 4–6 s of sustained critical pressure, freeing its ~40 GB footprint;
  - the next request autoloads, and auto-max re-measures the headroom, so it gets a smaller arena that fits;
  - the cost is one reload (+ prefix restore when `prefix_persist` is on) instead of a stalled generation.
- **Under the GUI,** its immediate unload usually fires first (reason `manual`). The engine adds the
  "still critical after a reload" case.

## 7. Parent verification (A/B)

No real weights are needed for steps 1–2.

1. **Synthetic rehearsal with a level file** (exact `t_pressure` flow, any free port):

   ```sh
   make -f tests/diag.mk nemo diag-synth -j6 && build/diag_synth cpu /tmp/pg/cpu
   echo normal > /tmp/pg/lvl
   NEMO_ADMIN_TOKEN=t NEMO_TEST_MEM_PRESSURE=/tmp/pg/lvl NEMO_LOCK_FILE=/tmp/pg/s.lock \
     NEMO_DEV_LOCK_DIR=/tmp/pg/dev.lockdir \
     build/nemo serve --weights-dir /tmp/pg/cpu --backend cpu --ctx 256 --arena-mb 1 --chunk 16 \
     --arena-warm off --port 0 --idle-min 0 --log-file /tmp/pg/log.jsonl
   ```

   Then:
   - `echo critical > /tmp/pg/lvl`.
   - Expect state `unloaded`, reason `pressure` after about 4–6 s (`curl -H 'x-nemo-admin: t'
     127.0.0.1:<port>/admin/status`) and a `pressure_unload` line in the log.
   - `echo normal > /tmp/pg/lvl`, then send one chat request. It should autoload and answer.
2. **Synthetic server with the real sysctl.** Start it as in step 1 but without `NEMO_TEST_MEM_PRESSURE`. Then run
   `sudo memory_pressure -S -l critical` (simulated pressure, no allocation).
   - First confirm that `sysctl kern.memorystatus_vm_pressure_level` reports 4 during the simulation.
   - Expect the same unload, and `idle.memory_pressure.source == "sysctl"` in status.
   - If `-S` does not move the sysctl, use `memory_pressure -l critical` (allocates until critical; quit other
     apps first) or skip to step 3.
3. **Real weights, parent-run under `tools/realrun_lock.sh`.** Run headless, so the GUI's own guard does not fire
   first: `nemo serve --arena-mb auto-max` with `idle.on_memory_pressure` true. Load, send a request, then let it
   go idle. Raise pressure with step 2's method, or by opening memory-heavy apps until `memory_pressure -Q` reports
   critical.
   - **A** (base `9de2161`, or this branch with `{"idle":{"on_memory_pressure":false}}` via `PUT /admin/config`):
     the model stays loaded. The next request's `decode_tok_s` collapses, and `vm_stat` swapouts rise.
   - **B** (this branch, default): a `pressure_unload` event within about 6 s of sustained critical, with the
     footprint freed (`/admin/status.memory.footprint` drops). Release the pressure, send a request:
     `model_load trigger:request`, and an auto-max `arena_requested` / `headroom_at_load` that reflects the
     re-measured headroom. Decode is at normal speed.
   - **Decision rule:** accept if B unloads only while idle (no `request` event with `cancel_reason`), the reload
     decodes at the healthy rate, and A reproduces the stall. If B unloads during normal agent use with no real
     memory shortage (look for `memory_pressure` lines with `level: critical`), raise `kPressureCriticalSamples` or
     `kPressureSampleMs` (§8).

## 8. Risks / open questions

1. **Default on for headless `nemo serve`.** This is the key's documented design default (`true`, GUI default
   `true`). Until now the server ignored the key; now a server started without a config acts on critical pressure.
   Opt-out: `{"idle":{"on_memory_pressure":false}}` in `--config`, or the same through `PUT /admin/config` (live).
   No CLI flag was added, to keep the GUI flag contract unchanged. If the parent wants an opt-in default, change
   one line (`config.hpp:75`) plus the docs default.
2. **Level-only trigger.** A collapse can begin while the kernel still says `warning`, with heavy swap or a full
   compressor. A secondary trigger (for example warning + `avail_bytes` below the planned caches for N samples)
   is a possible follow-up. The status and log now carry `avail_bytes`, so the parent's real runs can calibrate
   it.
3. **Reload thrash under sustained critical.** If requests arrive more than about 4 s apart, each one reloads.
   This is mitigated by auto-max re-measuring the headroom at each load. A cooldown or backoff, or "do not unload
   twice within N minutes", is left as a follow-up; the parent's step 3 shows whether it is needed.
4. **A generation already running under pressure stays slow.** Interrupting it is out of scope by design.
5. **GUI + engine both on.** Both only ever unload an idle model, so they cannot conflict. A racing
   `POST /admin/unload` during a pressure unload ends in `unloaded`, reason `manual`. This is the same race the
   idle timer already has.
6. **`memory_pressure -S`.** Whether it moves `kern.memorystatus_vm_pressure_level` is not verified here: it
   needs sudo and simulated host pressure, which is out of bounds for this task. Step 2 checks it first.
7. **`Core::set_memory_probe`** must be called before `start()`. The engine thread calls the probe without the
   lock. It is a test hook; production uses the constructor's sysctl or env probe.
8. **Merging into current `main` (`998fdeb`, perf2-prefetch-budget merged after this branch's base).** A read-only
   `git merge-tree` shows one textual conflict, in the `tests/test_serve.cpp` test registry in `main()`. Both
   branches appended one line, and the resolution keeps both:

   ```
   {"pressure_unit", test_pressure_unit}, {"core_pressure", test_core_pressure},
   {"prefetch_config", test_prefetch_config},
   ```

   `docs/design-gui-app.md`, `docs/serve-api.md`, `gui/Sources/NemoKit/Config.swift`, `ConfigTests.swift` and
   `src/server/config.cpp` auto-merge. After the merge, re-run `tests/run_serve.sh opt` and `cd gui && swift test`
   (the merged suites were not run here).
