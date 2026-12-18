# REPORT — P4, GUI side: orphan adoption, memory-pressure unload, idle countdown, dev lock, slots

Branch `p4-gui` off main `5adc9d1` (P3 merged). Design: `docs/design-gui-app.md` §3 (idle, memory pressure), §4
(Model / Advanced), §9 P4, §10.4 (quit stops the server). It builds on P3 (`REPORT-gui.md`).

The server half of P4 is **P4a** (branch `p4a`). That branch did not exist while this one was written. The GUI
codes against the five agreed contracts (§3) and checks the running server's capabilities at run time, so it works
against the P1–P3 server on `main` today and against a P4a server after the merge. No engine source is touched, and
neither is the root `Makefile`.

Everything here was tested on **synthetic models and fixtures only**: `build/diag_synth`, fixture `server.lock`
files, and a stub HTTP server. No test opens `weights/**`, a real `tekken.json` / `params.json` / `manifest.json`, or
`~/Downloads/**`. The app itself was never launched, because its default settings load the real weights; that is
the parent's manual pass (§9).

## 1. What it adds

- **Orphan adoption** (`server.lock`). The app scans `~/Library/Application Support/NemoEngine/server.lock` on
  launch and on **Server ▸ Scan for Orphaned Server** (also a button on the Dashboard and in Advanced).
  - If the lock is stale (pid gone, a recycled pid that is not `nemo`, or `/health` unreachable while the lock is
    free), the app removes it.
  - If the server is alive and healthy, a banner says *"A NemoEngine server is already running (pid N, port P, state)"*
    and offers **Adopt**, **Stop it** and **Dismiss**.
  - **Adopt**: the app attaches with the lock's host, port and admin token, then manages the server like one it
    started: load, unload, reload, stop, Restart, and **Quit stops it** (§10.4).
  - **Stop it**: `POST /admin/shutdown` with the lock's token when that token works; otherwise SIGTERM. The app
    then polls until the process is gone, escalating to SIGKILL after 10 s.
  - While a live orphan is shown, the app never starts a second server: launch start is deferred, and Start shows a
    toast instead.
- **Memory-pressure unload**, when `idle.on_memory_pressure` is on.
  - `DispatchSource.makeMemoryPressureSource` watches `.normal`, `.warning` and `.critical`. Only `.critical`
    unloads; `.warning` is logged.
  - It unloads only a model that is loaded and `ready`: no request active and none queued. Unloads are at least
    60 s apart. It calls `POST /admin/unload` with `force:false`, so the server's 409 also guards against a request
    that slips in.
  - A critical event that arrives during a request is deferred and decided again once the server is back to `ready`.
    The kernel only sends another event when the level changes.
  - The reason appears in the log (`reason: memory pressure`), in the status line (*"Idle — model unloaded under
    memory pressure (loads on next request)"*) and in a notification (*"Model unloaded: memory pressure"*) under the
    existing "Idle / memory-pressure unload" notification toggle.
- **Idle countdown**.
  - The menu-bar state line and the Dashboard show `Ready · unloads in 12:40` (h:mm:ss from one hour up), computed
    from `idle.unload_at`.
  - The countdown is hidden when `unload_at` is absent or null, when the phase is not `ready`, or when the value is
    more than 5 s in the past.
  - The Dashboard row "Idle unload" also says whether the next request reloads the model ("loads on next request")
    or not ("manual load"), and says "paused while a request runs" while busy. On a P1–P3 server it says *"not run
    by this server build"*.
  - The transition to `unloaded` (reason `idle`) posts the existing idle notification. The text depends on
    autoload: "It reloads on the next request." or "Load it from the NemoEngine menu."
- **Dev-lock display**. When `/admin/status` carries `dev_lock`, the Dashboard and Advanced show one of:
  - "held by this server while the model is loaded (path)"
  - "held by another process (dev bench): `<owner line>` (path)", with the owner read from `<lockdir>/owner` as
    written by `tools/realrun_lock.sh`
  - "free; taken while a model is loaded"
  - "not used (Respect the dev lock is off)"

  Without `dev_lock` nothing is shown.
- **Slots**. Model ▸ Context window has a "Conversation slots" segmented control (1 / 2) with the note *"2 slots: two
  conversations keep their prompt cache"*. It writes `model.slots`.
  - Validation: 1–2 only, and 2 slots only up to a 256K context (design §5.4.9: each slot reserves a full KV window).
  - The memory estimate and the preset table count KV and GDP state × slots.
- **Advanced keys** re-checked against the design: `EngineArgs.advancedConfigKeys` is the 20-key design table, and a
  test parses design §4 to keep it equal (§3.4).

## 2. File map

New

| File | Lines | What |
|---|---|---|
| `gui/Sources/NemoKit/ServerLock.swift` | 550 | The lock and orphan-adoption model, listed below |
| `gui/Sources/NemoKit/Idle.swift` | 160 | Idle and memory-pressure helpers, listed below |
| `gui/Tests/NemoKitTests/ServerLockTests.swift` | 351 | 11 tests: parse, decision matrix, read + flock, stale removal, scan against a stub server, `AdoptedServer` exits, escalation, `OrphanStopper` |
| `gui/Tests/NemoKitTests/IdleTests.swift` | 174 | countdown, status lines, idle summary, P4 status decode + capabilities, lenient decoding, memory-pressure matrix, dev-lock lines |

`ServerLock.swift` contains:
- `ServerLockInfo` (parse and serialize the lock JSON)
- process facts (`kill(pid,0)`, `proc_pidpath`)
- `OrphanDecision.decide`: the pure decision table
- `ServerLock`: read (≤ 64 KiB), the flock probe, `/health` + `/admin/status` probe with the lock token, scan,
  and a guarded `removeStale`
- the `ServerHandle` protocol (`ServerProcess` and `AdoptedServer`)
- `AdoptedServer`: a pid watcher that synthesizes the stdout lifecycle events and the exit summary
- `OrphanStopper`: SIGTERM, then a grace period, then SIGKILL, then poll until gone

`Idle.swift` contains:
- `IdleDisplay`: countdown, staleness, autoload label, Dashboard summary
- `StatusText.line`: the menu-bar line with countdown and unload cause
- `MemoryPressureLevel` / `MemoryPressurePolicy` (pure) / `MemoryPressureAction` (`unload` / `later` / `ignore`)
- `DevLockDisplay`

Changed

| File | Change |
|---|---|
| `gui/Sources/NemoKit/AdminClient.swift` | Status decoding is lenient: only `state` is required, and a field of an unexpected type is dropped, never fatal. Adds `idle.autoload`, `idle.unload_at` (unix seconds; ms and ISO-8601 tolerated), `dev_lock {held, path, owner}`, and `ServerCapabilities` (§3.0). `ConfigTiers` and `ConfigPutResult` tiers are capability-aware |
| `gui/Sources/NemoKit/EngineArgs.swift` | `advancedConfigKeys` (the 20 design keys). `flagOnlyConfigKeys` → `legacyFlagOnlyConfigKeys` and `storedOnlyConfigKeys` → `legacyStoredOnlyConfigKeys`, used only for P1–P3 servers |
| `gui/Sources/NemoKit/ServerProcess.swift` | The P3 seam (`OrphanFinder`, a `ServerLock` stub that always returned nil) is removed |
| `gui/Sources/NemoKit/ServerState.swift` | `statusLine(autoload:)`: "Idle — model unloaded [after idle] (loads on next request \| manual load)"; `isUnloadedOrUnloading` |
| `gui/Sources/NemoKit/Validation.swift`, `MemoryEstimator.swift` | Slots rules; `MemoryConstants.twoSlotMaxCtx = 262144`; estimate × slots; `Format.countdown` |
| `gui/Sources/NemoKit/Config.swift` | Comments only: server reality per phase |
| `gui/Sources/NemoEngineApp/AppModel.swift` | Below |
| `gui/Sources/NemoEngineApp/Views/*`, `App.swift` | `OrphanBanner` in the Dashboard and the menu popover; Dashboard rows "Adopted server", "Idle unload" (1 s `TimelineView`) and "Dev real-run lock"; the Scan action in the Server menu, Dashboard and Advanced; the slots picker; texts for the memory-pressure and dev-lock toggles; a capability-aware caption on Advanced engine knobs |
| `gui/Sources/NemoSmoke/Smoke.swift` | Below |
| `gui/Tests/NemoKitTests/{AdminClient,Config,EngineArgs,Validation,ServerProcess}Tests.swift`, `TestSupport.swift` | P4 tier assertions; `testP4SettingsRoundTrip` (`idle.*`, `model.slots`, `respect_dev_lock`, all advanced keys); `testAdvancedKeysAreTheDesignTable`; a flag-only test that adapts to whichever `config.cpp` is present; `testSlots`; `StubHTTPServer` (a POSIX socket on 127.0.0.1:0) |
| `tests/gui_smoke.sh` | Header only: the orphan case, and HOME isolation |
| `README.md`, `docs/client-wiring.md`, `docs/serve-api.md` | Docs reconcile (§8) |

`AppModel.swift` changes:
- `process` is now `any ServerHandle`: an owned `ServerProcess` or an `AdoptedServer`. The admin token in use is
  the app's own or the lock's.
- launch scans before the start; a live orphan defers it
- `start` scans first
- `scanForOrphan`, `adoptOrphan`, `stopOrphan`, `dismissOrphan`
- the memory-pressure source and policy, including the deferred re-check
- the unload-cause bookkeeping and notification texts
- idle countdown and summary, the dev-lock line, the slots estimate
- `handleStatus` and the config PUT use `ServerCapabilities`

`Smoke.swift` changes:
- `Watch` takes `any ServerHandle`, and each spawned server gets `HOME=<scratch>/<case>/home`
- lifecycle: capabilities printed; idle checks adapt to the server (P4: `unload_at` ≈ now + 15 min, the countdown
  line, the server's own `server.lock` contract, and `dev_lock` held while loaded); `/v1/messages` adapts (404 →
  "P2", else ok); an empty-path PUT `{"model":{"advanced":{"tekken":"","kernels_dir":"","arena_warm_file":""}}}`
  followed by unload, load, ready and chat
- **new case `orphan-adopt`** (§7)

## 3. Contracts as implemented

### 3.0 Telling P4 servers apart

`ServerCapabilities(status:)` sets `p4 = true` when `idle.timer` is present and is not `"not_implemented"`, or when
`dev_lock` is present. Otherwise the server is legacy (P1–P3).

What depends on it:
- The tier logic. On a legacy server the 15 flag-only advanced knobs show "Restart to apply" and
  `model.respect_dev_lock` shows no tier, which is the P3 behaviour. On a P4 server every `model.*` key is a reload,
  as the server reports.
- The idle texts.
- The smoke's adaptive checks.

The capability is re-derived from every status poll, so an app upgraded across a server swap picks it up.

### 3.1 Auto-idle (`idle.minutes`, `idle.autoload`, `idle.load_on_start`; `GET /admin/status.idle`)

- The GUI writes `idle.minutes` (0–720), `idle.autoload`, `idle.load_on_start` and `idle.on_memory_pressure` to
  `config.json`. It already did in P3; the toggles now round-trip in `testP4SettingsRoundTrip`.
- It reads `idle.unload_at` as unix seconds. It also accepts a float, milliseconds (> 1e11), or an ISO-8601 string.
  `null` or absent means no countdown.
- It reads `idle.autoload` when the server reports it, and falls back to the config value.
- `idle.timer` is used only for the capability check and the "not run by this server build" text.
- `idle.on_memory_pressure` is the GUI's job (§1). The server only stores the key.

### 3.2 `server.lock`

- **Path**: `~/Library/Application Support/NemoEngine/server.lock` (`ServerLock.defaultURL`).
- **Contents**: `{"pid","host","port","started_at","version","admin_token"}`.
  - `host` defaults to `127.0.0.1`.
  - `started_at` is read as seconds (or milliseconds).
  - An empty `admin_token` counts as absent. A server with no token can be stopped but not adopted ("the lock
    carries no admin token").
  - Only `pid` and `port` are required.
- **Liveness**:
  - `kill(pid, 0)`; `EPERM` counts as alive.
  - `proc_pidpath` basename `nemo`, `nemo-*` or `nemo_*` counts as "looks like the engine".
  - flock test: `LOCK_SH|LOCK_NB` on the lock file; `EWOULDBLOCK` means held.
  - `GET /health` (2 s timeout).
  - `GET /admin/status` with the lock's token: the reported `pid` must equal the lock's pid.
- **Decision** (`OrphanDecision.decide`, pure):

  | Situation | Verdict |
  |---|---|
  | pid is one of the app's own processes | none |
  | pid dead | **stale** → removed |
  | pid alive but not the engine (recycled pid) | stale → removed (indeterminate if the lock is still held) |
  | `/health` unreachable, lock free | stale → removed |
  | `/health` unreachable, lock held | **unresponsive** → banner with Stop it / Dismiss |
  | healthy, status pid matches | **alive, adoptable** |
  | healthy, but 401 (token refused), no token, or pid mismatch | **alive, not adoptable** → banner with the reason, Stop it / Dismiss |
  | unreadable or garbage lock | stale when free, **indeterminate** when held: kept, logged |

- **Removal guard**: a stale lock is removed only if it is not flock-held and its bytes did not change since it was
  read. A server that starts during the scan keeps its fresh lock.
- **Adopted-server exit** (`AdoptedServer`): the app is not the parent, so the exit status is synthesized.
  - After a Stop / Quit SIGTERM: status 0.
  - After the SIGKILL escalation: SIGKILL.
  - Exit not requested, and the lock is gone or now names another pid (a clean exit removes the lock): status 0.
  - Exit not requested, and the lock was left behind: status 1, with the error *"the adopted server (pid N) exited
    unexpectedly; its exit status is unknown (server.lock was left behind)"*. The app treats this like a crash.
  - Signals are sent only while the pid is alive and still looks like the engine.

### 3.3 Dev lock

`AdminStatus.devLock` decodes `{"held":bool,"path":string,"owner":string?}`; any field may be missing. When the
lock is not held by this server, the owner line is read from `<path>/owner`. The `model.respect_dev_lock` toggle is
labelled with the path (`~/nemo-engine/.realrun.lockdir`). It is a reload key on P4 and stored-only on legacy servers.

### 3.4 `model.advanced.*` (20 keys)

- **Key names.** `advancedConfigKeys` uses the design names verbatim: `io_threads`, `prefetch`, `prefetch_depth`,
  `prefetch_width`, `dense_skip`, `dense_warm_threads`, `resident_at_load`, `sw_dense`, `mma_dense`, `mma_xs`,
  `spec_depth`, `lookup_ngram`, `lookup_min_ngram`, `mtp2_thresh`, `mtp2_q2_thresh`, `arena_warm_file`,
  `arena_warm_interval`, `kernels_dir`, `tekken`, `stall_factor`.
  - `testAdvancedKeysAreTheDesignTable` derives the list from the flags in design §4's Advanced paragraph.
  - `ConfigDocument` writes exactly these 20 under `model.advanced`. No other key is emitted.
- **The `flagOnlyConfigKeys` workaround.** It is not deleted, because this tree's `config.cpp` (P1–P3) still reads
  only 5 of the keys. It is renamed `legacyFlagOnlyConfigKeys` and applies only when the server is not P4. Against
  a P4a server it is inert.
- **The adaptive server test.** `testFlagOnlyKeysMatchTheServer` reads `src/server/config.cpp`:
  - If the file reads all 20 keys (P4a merged), the test asserts that every key is reload-tier.
  - Otherwise it asserts that the legacy set equals the keys written minus the keys read.
- **argv flags.** The GUI still emits the advanced argv flags at start (§5). That is harmless on P4: at start the
  flags equal the config, and a later PUT overrides them for the next load.

### 3.5 Slots

- `model.slots` is 1 or 2, reload tier, written to `config.json`.
- A P1–P3 server rejects 2 at start (usage error, exit 2, *"only 1 slot is supported (2 slots land in P4)"*) or on
  PUT (the per-key error shows under the field). Nothing crashes.

## 4. Decisions / deviations

- **A flock-held lock is never deleted.** The contract says to remove a lock whose pid is dead or whose `/health` is
  unreachable. The GUI adds one guard: while a process holds the flock, a lock that cannot be judged is kept and
  reported as *unresponsive* or *indeterminate*. This covers a hung server and a pid that does not resolve.
- **A recycled pid is stale.** A live pid whose executable is not `nemo*`, holding no flock, is treated as gone. The
  app never signals such a pid; neither `AdoptedServer` nor `OrphanStopper` will.
- **"Stop it" sends at most one signal path.** When `POST /admin/shutdown` with the lock token succeeds, the app
  only waits, with SIGKILL after 10 s. It does not also SIGTERM, because a second signal makes the server skip its
  snapshot save (exit 130).
- **The adopted server's exit status is synthesized** (§3.2). The app is not its parent, so `waitpid` is impossible.
- **Memory pressure**:
  - Only `.critical` unloads. `.warning` is logged.
  - There is a 60 s cooldown between pressure unloads.
  - A critical event during a request is deferred (`MemoryPressureAction.later`) and re-checked on each event or poll
    while `ready`.
  - The notification shares the "Idle / memory-pressure unload" toggle; there is no separate kind.
- **Memory estimate for 2 slots**:
  - KV and GDP state are counted × slots.
  - `arena_mb: auto` keeps the server's current one-window rule.
  - **Open question for P4a:** if the server's auto-arena formula subtracts 2 windows for 2 slots, the GUI's planned
    arena is about one KV window too high. Align after the merge.
- **The adopted server's config.** On Adopt the app does not PUT its `config.json`. The running server keeps its own
  settings, and Settings edits PUT as usual. The token, host and port come from the lock, never from `config.json`.

## 5. Merge reconcile items (P4a / parent)

1. **Empty strings for paths.** The GUI writes `""` for `model.advanced.arena_warm_file`, `kernels_dir` and
   `tekken`. P4a must treat `""` as "engine default", not as a path. The smoke's empty-path PUT followed by a reload
   and chat catches a server that does not.
2. **`put_config` precedence.** After a PUT, config overrides argv flags for the next load. The GUI relies on this,
   because it emits advanced flags at start. Keep it.
3. **`server.lock` location.** It must follow `$HOME`. The smoke gives each server `HOME=<scratch>/<case>/home`, and
   on a P4 server the lifecycle case asserts the lock is there: pid, port and token match, mode 0600,
   flock-held, adoptable from a fresh scan. A server that resolves home via `getpwuid` would write the user's real
   lock during tests; the check flags that.
4. **The flock must be on the final file.** An atomic write followed by flock of the renamed file is fine. Re-writing
   the lock later through a rename would drop the lock on the new inode. The GUI would then see "free" and could
   call a slow server stale.
5. **`dev_lock` shape.** `{held, path}` and an optional `owner`. If P4a names it differently, only
   `AdminStatus.DevLock` changes.
6. **`idle.unload_at`** is integer unix seconds while loaded and idle, `null` otherwise. During `busy` the GUI hides
   the countdown whatever the value.
7. **Docs rows owned by P4a, not edited here:** the `serve-api.md` rows for `idle.*`, `model.slots`,
   `model.advanced.*`, the status `idle` row, and the "Loading on request and the idle timer are P4" sentence. Those
   lines change with the server code, and editing them here would create merge conflicts.
8. **Root `Makefile`:** untouched. The P3 suggestion still applies: `gui:` and `test-gui:` → `scripts/build_gui.sh
   [--check]`.

## 6. Unverifiable here (sibling-branch behaviour)

- Everything a P4 server does: the idle timer, autoload blocking through a reload, writing and removing
  `server.lock`, the dev lock, all 20 advanced keys at reload, and 2 slots.
  - The GUI paths for these are unit-tested with fixtures and a stub server.
  - The smoke's P4 branches (countdown, the server's own lock, `dev_lock` held, every advanced key a reload) run
    only once P4a is merged. On today's server they take the legacy branch, which is what ran.
- P2 behaviour in the docs: field names and codes come from design §5.2 and the in-progress `REPORT-p2.md` in the
  `p2` worktree (uncommitted when read). `serve-api.md` §6 names that report as authoritative.

## 7. Test evidence (this branch, 2026-12-18)

All runs are on synthetic models and fixtures. The server is today's P1–P3 `nemo serve`, so the smoke printed
`server capabilities: p4=false` and took the legacy branches.

| Command | Result |
|---|---|
| `swift test --package-path gui` | **86 tests, 0 failures**, 1 skipped (the opt-in Keychain round trip). P3 had 64; new: `ServerLockTests` 11, `IdleTests` 8, `testP4SettingsRoundTrip`, `testAdvancedKeysAreTheDesignTable`, `testSlots`. Run 4 times in a row: green each time |
| `bash scripts/build_gui.sh --check` | **exit 0**: engine + app built, bundle assembled and signed, 86 tests, smoke **7 cases, 104 checks, 0 failed** (P3: 6 cases, 79 checks), `build_gui --check: OK`. Run twice, before and after the last code change; `tests/gui_smoke.sh --run-only` was run twice more |
| smoke `orphan-adopt` | Fixture lock for a live server → scan: alive and adoptable; own pid → none; wrong token → not adoptable (401). `AdoptedServer` follows the server to ready; chat; memory-pressure policy mid-generation → `later`, idle → unload → `unloaded` with the memory-pressure line; load; terminate as Quit does → exit 0 and machine `stopped`; stale lock removed. A second lazy server stopped via "Stop it" (`/admin/shutdown` + `OrphanStopper`) → gone, lock stale |
| Mutation: Adopt never allowed (`adoptable: false`) | smoke `orphan-adopt` FAILS; `swift test` 4 failures; restored |
| Mutation: memory pressure unloads mid-generation (`.busy` passes) | smoke `orphan-adopt` FAILS; `swift test` 1 failure; restored |
| `bash tests/run_serve.sh all` | exit 0 (111 s): `test_serve` 11 tests / 490 checks; `test_serve.py` opt + san 15 tests / 178 checks each; 0 failed |
| `bash tests/run_metal.sh all` | exit 0 (134 s): 25/25 tests, 261 checks, 0 failed |
| `bash tests/run_orchestrator.sh` | exit 0 (84 s): 21/21 tests, 324 checks, 0 failed |
| `bash tests/run_diag.sh all` | exit 0 (29 s): 13/13 + 8/8 tests, 647 + 282 checks, 0 failed |
| `make test-router` | exit 0: 29/29 tests, 553 checks, 0 failed |
| `make -f tests/kvsam.mk test-kvsam` | exit 0: 19/19 tests, 18 628 checks, 0 failed |

`swift build --package-path gui` (debug and release) gives 0 errors and 0 warnings under Swift 6 strict
concurrency.

## 8. Docs reconciled

- **`docs/client-wiring.md`.** "What works today" is now a phase table with three columns (piece, phase, behaviour
  of a build without that phase) covering P1, P2, P3, P4 (server), P4 (app + server) and P5 (issue #11). It also
  says how to recognise a P4 server.
  - The agent paragraph is phrased per build, not per date.
  - The config-file note says the app passes `--config`.
  - Headings changed from "lands with P2" to "(P2)" / "needs P2".
  - Troubleshooting gained `tool_choice_not_supported`, the orphan banner and the app's port-busy refusal. The
    `503 model_not_loaded` row now mentions idle unload and autoload.
- **`docs/serve-api.md`.**
  - Status marks: P2 is implemented on branch `p2`, and `REPORT-p2.md` there is authoritative.
  - Endpoint rows say "404 without it".
  - The §6 header is marked implemented, with field names checked against REPORT-p2 §3. Added from that report:
    `max_tokens: Field required`, `tool_choice_not_supported`, the dropped server tools listed in `x-nemo-ignored`,
    no `x_nemo`, whitespace-only blocks dropped, `message_delta.usage` carrying the final split (the design's example
    showed only `output_tokens`), 403 `permission_error`, and 503 → `api_error`.
  - OpenAI tool rows and the error table gained `tool_choice_not_supported`, `unsupported_tool_type` and
    `invalid_tool_message`. Legacy `functions` stays `tools_not_supported`.
- **`README.md`.** The GUI section uses the real commands (`scripts/build_gui.sh`, `open build/NemoEngine.app`,
  `scripts/build_gui.sh --check`), the settings location, `server.lock` and adoption, and says updates are P5
  (issue #11). The served-endpoints line is phrased per phase. REPORT-gui and this report are added to the reports
  table.

## 9. Parent manual pass (real weights; after the user frees memory; needs P4a merged for 2–4)

1. `scripts/build_gui.sh --check` should end with `build_gui --check: OK`. With P4a merged, the smoke should print
   `server capabilities: p4=true`.
2. **Idle countdown.**
   - Model ▸ Idle ▸ Unload after = 5 min (the stepper moves in 5-min steps; live tier). The menu line shows
     `Ready · unloads in 4:59`, ticking; the Dashboard "Idle unload" row shows the same plus "loads on next request".
     For a 1-min test: `T=$(python3 -c 'import json,os;print(json.load(open(os.path.expanduser("~/Library/Application Support/NemoEngine/server.lock")))["admin_token"])')`,
     then `curl -s -X PUT http://127.0.0.1:6366/admin/config -H "x-nemo-admin: $T" -d '{"idle":{"minutes":1}}'`
     (the app's next full PUT puts its own value back).
   - Send a request: the countdown disappears while busy and restarts after.
   - At 0 the state goes Idle, and the notification "Model unloaded after idle" appears if enabled.
   - The next request (or Load) reloads.
   - With autoload off, the line says "manual load".
3. **Memory-pressure unload.**
   - Model ▸ Idle ▸ "Unload early under critical memory pressure" on. With the model Ready and idle, run
     `sudo memory_pressure -S -l critical` (or `memory_pressure -l critical` to allocate until critical).
   - The log shows `critical memory pressure: unloading the idle model (reason: memory pressure)`; the state line
     reads "Idle — model unloaded under memory pressure"; the notification "Model unloaded: memory pressure"
     appears.
   - Repeat mid-generation: the log says "unload deferred — a generation is running", and the unload happens after
     the generation if the pressure is still critical.
   - With the toggle off, nothing is unloaded.
4. **Adopt an orphan.**
   - With the app Ready, force-quit the app (`kill -9 $(pgrep -x NemoEngine)`). The server keeps running:
     `pgrep -fl "nemo serve"`.
   - Relaunch with `open build/NemoEngine.app`. The banner shows "A NemoEngine server is already running (pid N,
     port 6366, ready)" and no second server starts.
   - **Adopt**: the Dashboard shows "Adopted server: pid N · version · started …"; Unload, Load and a settings
     change with reload work.
   - **Quit stops the adopted server**: `pgrep -fl "nemo serve"` is empty afterwards, and `server.lock` is gone.
   - Repeat with **Stop it** instead of Adopt: the server exits gracefully and the app can Start a new one.
   - Stale case: `kill -9` the server too, then relaunch. No banner appears, the log says "removed a stale
     server.lock: …", and the app starts normally.
5. **Dev lock.** With `respect_dev_lock` on and the model loaded, the Dashboard "Dev real-run lock" row says it is
   held by this server. Run `tools/realrun_lock.sh` from a shell while the app is unloaded: the row names that owner.
6. **Slots.**
   - Model ▸ Conversation slots = 2 at 128K: the memory table grows, and "Reload to apply" applies it.
   - At 512K the field shows "2 slots are offered up to a 256K context".
   - Two clients with different conversations alternate without losing `cached_tokens` (needs P4a).

## 10. Gaps (P5 / later)

- In-app updates from the source checkout are P5 (issue #11). No update UI exists.
- The adopted server's real exit code is unknown (§4). A crash of an adopted server shows as "exited unexpectedly".
- No automatic restart with backoff after a crash (as in P3).
- The `.warning` pressure level is never acted on. The threshold is a parameter of the policy, not a setting.
- The AppModel glue and SwiftUI views are not automatically tested; they are covered by the manual pass (§9). The
  pure pieces (decision, policy, countdown, texts, tiers) are unit-tested, and the adopt / stop / memory-pressure
  plumbing runs end to end in the smoke.
- The 2-slot memory estimate may need the auto-arena alignment noted in §4.
