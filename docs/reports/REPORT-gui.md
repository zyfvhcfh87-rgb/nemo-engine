# REPORT — P3: NemoEngine.app (SwiftUI menu-bar app + window)

Branch `p3` (off main `d7028a0`). Design: `docs/design-gui-app.md` §0–§4, §6, §7, §10, §11. Server contract:
`REPORT-serve.md`, `src/server/config.cpp`. No engine source changed, root `Makefile` untouched; the new files are
`VERSION`, `gui/**`, `scripts/build_gui.sh`, `tests/gui_smoke.sh`, this report.

**HARD GATE kept.** No test touches real weights. Everything automated runs on the synthetic models from
`make -f tests/diag.mk diag-synth` (CPU and Metal, KB–MB). Nothing opened `weights/`, real `tekken.json`/`params.json`/`manifest.json` or `~/Downloads/**`.
**The app itself was never launched**: its default config would auto-start `nemo serve` on `~/nemo-engine/weights`. The
real-weight pass is the parent's (checklist §8).

## 1. What it is

- `NemoEngine.app` is a menu-bar extra (`LSUIElement`, no Dock icon unless the window is open) plus a main window with
  six tabs: Dashboard, Model, Sampling, Clients, Logs, Advanced.
- It supervises one `nemo serve` child (`Contents/Helpers/nemo`), passing only `--config <config.json> --kernels-dir
  <bundle>/Contents/Resources --log-file <file>` plus non-default Advanced flags.
- It talks to the child only through stdout lifecycle lines and the admin API on `127.0.0.1`. The admin token is fresh per start and passed in the env `NEMO_ADMIN_TOKEN`; the API key comes from the Keychain via env `NEMO_API_KEY` and never goes on argv or into `config.json`.
- The GUI and the server read the same `~/Library/Application Support/NemoEngine/config.json`. The GUI keeps unknown keys in their original order and migrates the `version` field.
- Version identity is in `Info.plist` from day one: `CFBundleShortVersionString` comes from `VERSION` (`0.1.0`), `CFBundleVersion` is the commit count, and `NemoBuildCommit` is the short hash plus `-dirty`. The menu and the Dashboard "About" row show them. There is no update UI yet (P5).

## 2. File map

| File | Lines | Role |
|---|---:|---|
| `VERSION` | 1 | `0.1.0` (marketing version; P5 updates compare against it) |
| `scripts/build_gui.sh` | 78 | engine `make nemo` → `swift build -c release` → assemble + ad-hoc sign `build/NemoEngine.app`; `--check` adds `swift test` + headless smoke |
| `tests/gui_smoke.sh` | 35 | no args = `build_gui.sh --check`; `--run-only` = synthetic models + `nemo-gui-smoke` (uses the built bundle if present) |
| `gui/Package.swift` | 26 | SwiftPM, tools 6.0, macOS 15, no dependencies; products `NemoEngine`, `nemo-gui-smoke`, `NemoKit` |
| `gui/Resources/Info.plist` | 36 | template (`__VERSION__`, `__BUILD__`, `__COMMIT__`), `local.nemo.engine`, `LSUIElement`, `LSMinimumSystemVersion 15.0` |
| **NemoKit** (UI-free, tested) | | |
| `JSONValue.swift` | 405 | ordered JSON value + parser/printer (keeps key order and `1.0`), deep merge that keeps unknown keys |
| `Config.swift` | 492 | `NemoConfig` = the design §4 document with defaults; lenient decode (bad types → default + issue); `ConfigDocument` (raw doc + typed view + migration); `ConfigStore` (atomic save) |
| `Validation.swift` | 207 | inline validation → `ValidationIssue{key, severity, message, fix}` for every §4 range and rule (port free/range, LAN needs a key, weights files, ctx/arena/chunk, memory red/amber, advanced paths, gen ranges, …) |
| `MemoryEstimator.swift` | 189 | §4 memory model (5940 B/token + 60 MiB GDP, auto-arena rule, planned resident set, levels), preset table, formatting, memory-bar segments |
| `Ports.swift` | 60 | trial bind, next free port, `lsof` owner of a port |
| `EngineArgs.swift` | 140 | argv builder; `serve`/common flag tables mirror the C++ (unit-tested against the source); forbids `--api-key`; env builder; flag-only / stored-only key sets |
| `ServerProcess.swift` | 408 | `Process` supervisor: argv (no shell), line-split stdout/stderr, lifecycle-line + summary parsing, exit classification (0/1/2/3/130/128+N), SIGTERM → 10 s → SIGKILL, engine locator, log files + retention, P4 orphan seam |
| `ServerState.swift` | 302 | the §1 state machine (stopped/starting/unloaded/loading/ready/busy/stopping/error) as a pure reducer, with fault → one primary fix, glyphs + VoiceOver labels; `processAlive` is tracked separately from the shown phase |
| `AdminClient.swift` | 464 | typed `/admin/*` client (status, events SSE, config GET/PUT, load/unload/shutdown/cancel/reset-cache, logs), Clients-tab tests, `ConfigTiers` |
| `Snippets.swift` | 235 | §7 client snippets (Hermes, OpenCode, Pi, OMP models/config, Claude Code, curl) generated from the live config, with per-format escaping |
| `Keychain.swift` | 80 | `SecretStore` (Keychain `local.nemo.engine`/`api-key`; in-memory for tests), key generator |
| `LogStore.swift` | 130 | ring buffer of engine log lines (diag JSON / plain / stderr), level filter + search, `request_end` summaries |
| **NemoEngineApp** | | |
| `App.swift` | 131 | `MenuBarExtra(.window)` + `Window("main")`, Server menu commands, single instance, Dock policy, quit → graceful stop, login-launch detection |
| `AppModel.swift` | 619 | `@MainActor @Observable` model: config (debounced save + PUT), start/stop/restart/load/unload, admin events + 1 Hz status poll, pending reload/restart, faults + fixes, notifications, launch at login, memory-pressure unload |
| `Views/MenuContent.swift` | 61 | popover: state line, URL, actions, effort picker, context preset, Open window, version, Quit |
| `Views/Dashboard.swift` | 194 | window shell (`NavigationSplitView`), Dashboard: server, endpoints, memory bar (live or planned), requests, about |
| `Views/Model.swift` | 162 | weights folder + five-file check, backend, ctx presets + memory table, arena, engine options, idle |
| `Views/Sampling.swift` | 105 | temperature/top-p/min-p/seed/max tokens/stop/policy, reasoning default/policy/expose/history |
| `Views/Clients.swift` | 93 | §7 cards: copy, live Test button, include-real-key toggle |
| `Views/Logs.swift` | 54 | level filter, search, follow, copy/clear/reveal |
| `Views/Advanced.swift` | 167 | network (port, LAN, API key ↔ Keychain, CORS, body, queue), model names, collapsed engine knobs, engine path, app settings, notifications |
| `Views/Common.swift` | 259 | shared rows: field issues, pending banners ("Reload to apply" / "Restart to apply"), per-phase actions, state line with progress/countdown |
| **NemoSmoke** | | |
| `Sources/NemoSmoke/Smoke.swift` | 421 | headless smoke: drives `ServerProcess` + `AdminClient` + `ServerMachine` against `build/nemo serve` (6 cases) |
| **NemoKitTests** | 1 342 | 64 XCTest cases (config, validation, memory, args, snippets, admin client, process, state machine, logs) |

## 3. Conformance table (setting → `config.json` key → server flag → tier)

How the setting reaches the engine (the *Via* column):

- **cfg**: through `config.json` (`--config`), which is what the server reads.
- **argv**: an Advanced flag, added only when it differs from the default.
- **env**: an environment variable.
- **GUI**: a GUI-only setting that the server stores and ignores.

The tier is what the GUI shows after `PUT /admin/config`.

| Setting (UI) | Key | Server flag | Via | Tier |
|---|---|---|---|---|
| Port | `network.port` | `--port` | cfg | restart |
| Allow LAN | `network.host` (`127.0.0.1`/`0.0.0.0`) | `--host` | cfg | restart |
| Require API key | `network.api_key_enabled` + Keychain | env `NEMO_API_KEY` (never `--api-key`) | cfg+env | restart |
| CORS origins | `network.cors_origins` | `--cors-origin` | cfg | live |
| Max body / Queue | `network.max_body_mb` / `queue_depth` | `--max-body-mb` / `--queue` | cfg | live |
| Weights folder | `model.weights_dir` | `--weights-dir` | cfg | reload |
| Backend | `model.backend` | `--backend` | cfg | reload |
| Context | `model.ctx` | `--ctx` | cfg | reload |
| Arena | `model.arena_mb` (`auto` \| MiB) | `--arena-mb` | cfg | reload |
| Dense / LM head | `model.dense` / `model.lm_head` | `--dense` / `--lm-head` | cfg | reload |
| Speculative decoding | `model.spec` | `--spec` | cfg | reload |
| Prefill chunk | `model.chunk` | `--chunk` | cfg | reload |
| Warm start | `model.warm_start` | `--arena-warm on\|off` | cfg | reload |
| Slots | `model.slots` (= 1) | — | cfg | reload |
| Aliases / Accept any name | `model.aliases` / `model.accept_any_model_name` | `--alias` / `--accept-any-model` | cfg | reload |
| I/O threads, prefetch, depth, width, dense skip | `model.advanced.{io_threads,prefetch,prefetch_depth,prefetch_width,dense_skip}` | `--io-threads`, `--no-prefetch`, `--prefetch-depth`, `--prefetch-width`, `--dense-skip` | cfg | reload |
| Other engine knobs | `model.advanced.{dense_warm_threads,resident_at_load,sw_dense,mma_dense,mma_xs,spec_depth,lookup_ngram,lookup_min_ngram,mtp2_thresh,mtp2_q2_thresh,arena_warm_file,arena_warm_interval,kernels_dir,tekken,stall_factor}` | same names as flags | argv | **restart** (see §7) |
| Respect dev lock | `model.respect_dev_lock` | — | GUI (stored) | — |
| Temperature / Top-p / Min-p | `gen.temperature` / `top_p` / `min_p` | `--temp` / `--top-p` / `--min-p` | cfg | live |
| Seed | `gen.seed` (`null` = random) | `--seed` | cfg | live |
| Max tokens | `gen.max_tokens_default` | `--max-tokens` | cfg | live |
| Stop strings | `gen.stop` | — | cfg | live |
| Sampling policy | `gen.sampling_policy` | `--sampling-policy` | cfg | live |
| Reasoning default / policy | `reasoning.default` / `policy` | `--reasoning-effort` / — | cfg | live |
| Reasoning expose / history | `reasoning.expose` / `history` | `--reasoning-expose` / `--reasoning-history` | cfg | live |
| Tools | `tools.enabled` | — | GUI (stored) | — |
| Idle minutes / autoload / load on start / memory pressure | `idle.minutes` / `autoload` / `load_on_start` / `on_memory_pressure` | `--idle-min` / `--autoload` / `--load-on-start` / — | cfg | live (timer is P4) |
| Log level | `app.log_level` | `--log-level` | cfg | restart |
| Log file | — (per start, `~/Library/Logs/NemoEngine/engine-YYYYMMDD-HHMMSS.jsonl`) | `--log-file` | argv | restart |
| Kernels | — (bundle `Contents/Resources`; `model.advanced.kernels_dir` overrides) | `--kernels-dir` | argv | restart |
| Launch at login, start on launch, notifications, log retention, log prompts, engine path | `app.*` | — | GUI | live (GUI) |

Guards (all unit-tested against the C++ source):

- **Flag tables match.** `EngineArgsTests.testAcceptedFlagsMatchTheServerSources` parses `src/server/config.cpp` and
  `src/app/engine_host.cpp` (`parse_common_option`) and checks that the GUI's `serve` and common flag tables equal the server's, value-taking included.
- **Every emitted flag is accepted.** `testEveryEmittedFlagIsAcceptedByTheServer` builds argv with every Advanced knob changed and validates it against those tables. `EngineArgs.build` refuses unknown flags, a missing value, and `--api-key`.
- **Every read key is written.** `ConfigTests.testWritesEveryKeyTheServerReads`: every `d.field(...)` key in `config.cpp` exists in the GUI document.
- **Flag-only keys are exact.** `EngineArgsTests.testFlagOnlyKeysMatchTheServer`: the flag-only set equals the keys the GUI writes minus the ones `config.cpp` reads, and each of them reaches argv.
- **Memory constants match.** `MemoryEstimatorTests` checks the constants (5940 B/token, 60 MiB, the auto-arena rule) against `config.cpp` and reproduces the §4 preset table.
- **Snippets are verbatim.** `SnippetsTests` compares against the §7 code blocks in the design doc.

## 4. Build and run

```sh
scripts/build_gui.sh            # make nemo + swift build -c release → build/NemoEngine.app (ad-hoc signed)
scripts/build_gui.sh --check    # … + swift test + headless smoke; non-zero exit on any failure
tests/gui_smoke.sh              # = scripts/build_gui.sh --check
tests/gui_smoke.sh --run-only   # smoke only (synthetic models; uses build/NemoEngine.app if present)
swift test --package-path gui   # NemoKit unit tests
open build/NemoEngine.app       # the app (parent only — default config loads ~/nemo-engine/weights)
```

Bundle layout:

```
build/NemoEngine.app/Contents/
  Info.plist            local.nemo.engine · LSUIElement · LSMinimumSystemVersion 15.0 · 0.1.0 (N) · NemoBuildCommit
  MacOS/NemoEngine      SwiftUI app
  Helpers/nemo          the engine (build/nemo)
  Resources/kernels/{gdp,dsa,mxfp4,backend,vision}/*.metal   → app passes --kernels-dir Contents/Resources
  PkgInfo
```

The engine is located in this order: Advanced → Engine path; then the bundle `Contents/Helpers/nemo` (whose `kernels_dir` is
`Contents/Resources`); then env `NEMO_ENGINE_BIN` for `swift run` during development.

## 5. Test evidence (this branch, 2026-12-18)

| Check | Result |
|---|---|
| `swift build` (debug + release) | clean, 0 warnings (Swift 6 language mode, strict concurrency) |
| `swift test --package-path gui` | **64 tests, 0 failures**, 1 skipped (real Keychain round trip; opt-in `NEMO_TEST_KEYCHAIN=1`) |
| `tests/gui_smoke.sh` (= `build_gui.sh --check`) | **exit 0**, about 25 s: bundle `0.1.0 (122)`, `NemoBuildCommit d7028a0-dirty` (pre-commit tree), signed + `--verify --deep --strict`; 64 tests; smoke **6 cases, 79 checks, 0 failed**; `build_gui --check: OK` |
| Mutation: hide `Contents/Resources/kernels/dsa` | `bundle` case FAILS in 0.3 s (`error(loadFailed)`, chat 503), other cases ok; restored, `codesign --verify --deep --strict` ok |
| `bash tests/run_serve.sh all` | exit 0 (96 s): `test_serve` 11 tests / 490 checks, `test_serve.py` opt + san 15 tests / 178 checks each, 0 failed |
| `tests/run_metal.sh all` | exit 0 (120 s): 25/25 tests, 261 checks, 0 failed |
| `tests/run_orchestrator.sh` | exit 0 (79 s): 21/21 tests, 324 checks, 0 failed |
| `tests/run_diag.sh all` | exit 0 (29 s): 8/8 tests, 282 checks, 0 failed |
| `make test-router` | exit 0: 29/29 tests, 553 checks, 0 failed |
| `make -f tests/kvsam.mk test-kvsam` | exit 0: 19/19 tests, 18 628 checks, 0 failed |
| `make -f tests/diag.mk nemo` | exit 0 (up to date) |

Smoke cases (`gui/Sources/NemoSmoke/Smoke.swift`, synthetic models, `--port 0 --arena-mb 1`, `warm_start` off):

1. **lifecycle**
   - spawn → `listening` line → `ready`
   - `/health`, `/admin/status`, SSE first frame `state: ready`
   - 1-token `/v1/chat/completions`, a `request_end` event, `/v1/models`; `/v1/messages` returns 404 (P2)
   - Config:
     - partial PUT `model.ctx` reports `needs_reload` and `config_pending`
     - unload → `unloaded(manual)` → load, with `load_phase` events → ctx 4096 → chat
     - full-document PUTs:
       - a live key is applied
       - `model.ctx` needs reload
       - a flag-only knob: the server says reload, the GUI shows restart
       - `model.respect_dev_lock` gets no tier
       - an invalid `top_p` returns `errors[]`
     - GET keeps GUI-only keys
   - `/admin/logs`
   - SIGTERM → exit 0 with summary → machine `stopped`; `exited` is the last event; log file written.
2. **lazy+admin-shutdown**: `--load-on-start lazy` → `unloaded(startup)`, chat 503 → `/admin/load` → ready →
   `POST /admin/shutdown` → exit 0 → `stopped` (a shutdown from elsewhere is a normal stop).
3. **port-busy**: an occupied port gives a validation error with the fix "Use next free port", the `lsof` owner and the next free port. The server exits 3, and the fault is `portBusy` / Use next free port.
4. **missing-weights**: validation error with the fix "Choose…". The server exits 1, and the fault is `weightsMissing` / Choose weights.
5. **load-failed+retry**: a scratch copy of the synthetic model with `experts.bin` cut in half passes validation (presence only).
   - The server reports `load failed: manifest out of range: …` and stays up in `error` with `processAlive`.
   - The status `model.error` refines the fault message, and Dismiss does not hide a live server.
   - After the file is restored, `/admin/load` on the **same process** reaches `ready`, then chat works and the stop is clean.
6. **bundle**: Info.plist keys; `EngineLocator` resolves `Helpers/nemo` with the `Contents/Resources` kernels; the
   bundled engine with the bundled kernels serves the **Metal** synthetic model → chat → clean stop. The engine log shows
   `--kernels-dir …/NemoEngine.app/Contents/Resources` in argv.

## 6. Design conformance notes

- **§1 states.**
  - The menu-bar glyph is distinct for each state (never colour alone), with a VoiceOver label and an announcement on change. The busy pulse is off under Reduce Motion.
  - The state line shows the load phase (`ws_open` … `tokenizer`) and a progress bar sized by the last measured load time, persisted in UserDefaults.
  - An "unresponsive" badge appears after 3 missed polls while the pid is alive; the process is never auto-killed.
  - A fault maps to one primary fix: port busy → Use next free port; weights → Choose…; crash → Restart; usage → Settings; load failed → Retry.
- **§2 process model.**
  - One child process, argv only, no shell.
  - Stop is SIGTERM, then SIGKILL after 10 s. Quit stops the server gracefully first (`applicationShouldTerminate` → `.terminateLater`).
  - Single-instance check; the Dock icon appears only while the window is open.
  - A login launch starts the server lazy (§3).
- **§3 idle.**
  - The settings are written and validated. The countdown is driven by `status.idle.unload_at` (seconds, ms or ISO-8601 are accepted), so it lights up when P4 ships the timer.
  - The idle-unload notification exists (off by default).
  - Memory pressure (critical) unloads a ready model when `idle.on_memory_pressure` is set.
- **§4 settings and memory.**
  - The tier banner shows "Reload to apply" (unload → load) or "Restart to apply".
  - The context picker shows the six presets with KV, auto arena and planned set; the memory bar shows live `status.memory` or the planned estimate.
  - Red = manual arena with planned > 60 % RAM; amber = auto arena < 16 GiB. Both are inline warnings.
- **§6 and §7 Clients.**
  - Six cards, each with a live Test button: chat with 1 token, `/v1/models`, and `/v1/messages` (reports "P2").
  - With the key off, snippets carry `nemo-local`. With the key on, they carry a placeholder unless "include real key" is toggled.
- **§10 logs.**
  - One JSONL file per start in `~/Library/Logs/NemoEngine/`, pruned by `app.log_retention_days`.
  - The Logs tab backfills `/admin/logs?tail=200`, then follows SSE, with dedupe and a level filter.
- **§11 accessibility.**
  - Labels on the status glyph and actions; `Text(verbatim:)` for engine output and snippets.

## 7. Gaps, deviations, deferred

- **Updates (P5)**: no update UI. Only the version identity is embedded (`VERSION`, `CFBundleVersion`, `NemoBuildCommit`).
- **Idle timer (P4)**: GUI settings only. The countdown appears once the server sets `idle.unload_at`.
- **Orphan adoption (P4)**: the seam is `OrphanFinder` / `ServerLock.findOrphan()`, which returns nil. An orphaned server from a crashed GUI is not adopted yet, so its port shows as busy, with the owner from `lsof`.
- **Launch at login**: implemented with `SMAppService.mainApp` (register/unregister, status shown). Login-launch detection uses the
  `keyAELaunchedAsLogInItem` Apple-Event property. It is best effort, and if missed the start is eager. It is not exercisable without launching the app.
- **Notifications**: all five design kinds (crash, load failed, port busy, arena clamped, idle unload) are wired with
  toggles. They post only when running inside the `.app`, because `UNUserNotificationCenter` needs a bundle. "Update available" is P5.
- **Advanced engine knobs are restart, not reload (deviation from §4 "all reload")**:
  - `config.cpp` reads only `io_threads`, `prefetch`, `prefetch_depth`, `prefetch_width` and `dense_skip` from `model.advanced`. The other 15 knobs reach the engine only as argv flags, so they apply at process start.
  - The server's `tier_of` reports every `model.*` change as `needs_reload`. `ConfigTiers` therefore moves the flag-only keys to "Restart to apply" and drops the stored-only `model.respect_dev_lock`. The smoke confirms this against the live server.
  - Server-side fix (suggested): read the remaining `model.advanced.*` keys in `apply_config_doc` so they become real reload-tier settings. Then empty `flagOnlyConfigKeys` and stop emitting the argv flags.
- **Stored only**: `model.respect_dev_lock`, `tools.enabled` and `app.log_prompts` are kept in `config.json` and shown, but nothing acts on them yet.
- **Log naming**: the design describes one rolling engine log. The engine opens `--log-file` with `"w"`, so the GUI uses one file per start
  (`engine-YYYYMMDD-HHMMSS.jsonl`) plus retention pruning, which avoids truncating the previous run.
- **Not done**:
  - no automatic restart with backoff after a crash; the user gets a notification and the Restart button
  - no app icon (`AppIcon`): the bundle uses the generic icon; the menu bar uses SF Symbols
  - no notarization: ad-hoc signing only
- **The app UI is not automatically tested.** Coverage is NemoKit unit tests plus the headless smoke of the exact
  process and admin plumbing the app uses (`ServerProcess`, `AdminClient`, `ServerMachine`, `EngineArgs`, `ConfigDocument`). The SwiftUI
  views and `AppModel` glue are covered by the parent's manual pass.

### Server observations (from building against P1; no server change made)

1. **Load failure keeps the server alive.**
   - The state goes to `error` (`reason: load_failed`) and the process keeps listening. `/admin/load` retries, and the cause appears in `status.model.error` and in a `warn` event.
   - The GUI tracks `processAlive` separately from the displayed phase. In that case Retry means `/admin/load`, not a second spawn, and Stop and Quit still stop the process.
   - The kernel-hiding mutation test found this: before the fix, Retry would have spawned a second server.
2. **Partial PUT replaces the stored doc.** A partial `PUT /admin/config` replaces `c.doc`, so keys outside the partial doc disappear from `GET` until the next full PUT. The GUI always PUTs the full document.
3. **Full-doc PUT overrides the `--arena-mb` flag.** A full-document PUT with `model.arena_mb: "auto"` overrides an `--arena-mb` flag for the next load (config > flag after a PUT). The GUI never passes `--arena-mb`, so this only matters for tests. In the smoke a synthetic slot is about 2 KB, so the smoke reloads only after partial PUTs.
4. **The admin API needs a loopback Host.** "Allow LAN" therefore binds `0.0.0.0`, which keeps loopback working for the GUI. A specific LAN IP as host gets a validation warning, because the GUI could not administer the server on it.
5. **Warm-start snapshot.** `~/.cache/nemo-engine/arena-warmstart.bin` is shared with the CLI. The smoke always sets `warm_start: false`, and no `arena_warm` events appear in the smoke logs.

## 8. Parent manual-pass checklist (real weights; after the user frees memory)

1. `scripts/build_gui.sh --check`. It should end with `build_gui --check: OK`.
2. `open build/NemoEngine.app`. A menu-bar glyph appears, with no Dock icon. With default config the server
   starts eager: Starting → Loading with phase text (`ws_open` → `bind_weights` → … → `tokenizer`) → Ready in about 6 s.
3. Popover: the URL `http://127.0.0.1:6366/v1` copies. Change Effort to low; `GET /admin/config` shows `reasoning.default: low` (live, with no banner).
4. Clients: run Test on each card. Chat and Models should be OK; Claude Code / Messages should report "not available until P2". Paste the curl snippet into a terminal; it should work.
5. Model: pick 128K. The memory table and bar update, and "Reload to apply" appears. Click it: unload → load, then `status.model.ctx` = 131072.
6. Advanced: change Stall factor. "Restart to apply" should appear, not reload. Click it: the server restarts, and the new
   `--stall-factor` shows in the Logs tab start line.
7. Errors:
   - Occupy 6366 (`python3 -m http.server 6366`) → Start → "Port 6366 is in use" with the `lsof` owner → Use next free port → Ready on 6367. The snippets follow the new port.
   - Point the weights folder at an empty directory → inline error with "Choose…".
8. Send a long prompt from a client. The menu bar pulses, the state line shows prefill/generating tok/s, and Cancel works.
9. Quit from the menu while Ready. The server stops gracefully (the snapshot is saved), and no `nemo` process remains (`pgrep -fl "nemo serve"`).
10. Advanced → Launch at login on. Log out and back in: the server is listening with the model unloaded (lazy). Then turn it off again.
11. VoiceOver: the status glyph is announced with its state, and state changes are announced.

## 9. Root Makefile wiring (suggested; not applied)

```make
.PHONY: gui test-gui
gui:      ; scripts/build_gui.sh
test-gui: ; scripts/build_gui.sh --check
```

`build/NemoEngine.app` is already under `build/`. `gui/.build/` is ignored by `gui/.gitignore`.
