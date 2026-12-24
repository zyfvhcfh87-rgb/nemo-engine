# NemoEngine — GUI app + local API server (design)

Status: design only, nothing implemented. Branch `gui` off `396a93b`. Grounded in `src/main.cpp`,
`src/core/{model,chat_template,sampler,mtp}.hpp`, `tests/diag.mk`, REPORT-{startup,warm-start,spec-chat,arena,kvsam,
orchestrator,tokenizer}.md, docs/decode-speed-round7-levers.md. Toolchain checked on this Mac: Swift 6.4.4, Xcode 27.3
(27C47), macOS 27.2.1 arm64 (nothing was built). Weights, `tekken.json`, `manifest.json` were not opened.

## 0. Decisions at a glance

| Topic | Decision |
|---|---|
| Where HTTP lives | New `nemo serve` subcommand inside the C++ engine process (std/POSIX sockets, no deps). GUI is a separate SwiftUI app that spawns and supervises it. |
| APIs | One port. OpenAI: `/v1/models`, `/v1/chat/completions`, `/v1/completions`. Anthropic: `/v1/messages`, `/v1/messages/count_tokens`. Admin: `/admin/*` (token-gated). |
| Default port / bind | `6366` ("NEMO" on a keypad; 8000/8080/8888/47831 are taken by other local servers here), `127.0.0.1` only. |
| Concurrency | One engine thread, one generation at a time, FIFO queue (depth 4), then 429/529. Batching stays out of scope. |
| Auto-idle | Default 15 min. Unload = destroy model in-process, keep the process listening; next request blocks while the model reloads (~6 s) with SSE keep-alives. |
| Prefix reuse | Strict-extension reuse (as the chat REPL) + rollback to the last prompt via `truncate` + `restore_gdp`. Works with `--spec off` and `--spec auto` (auto resumes its MTP rows and rolls back from a dedicated GDP prefix bank, REPORT-perf-prefix-auto.md); with `--prefix-checkpoints N` both also roll back to message-boundary GDP checkpoints inside a partly shared prompt (path `k`, REPORT-perf-prefix-ckpt.md / REPORT-perf2-ckpt-auto.md); `mtp` / `lookup` reset the slot every request. |
| Tools | Supported from P2 on both APIs (template already encodes tools/tool calls/results); P1 answers 400 to `tools`. |
| GUI | SwiftPM package in `gui/`, `scripts/build_gui.sh` assembles `NemoEngine.app` (menu-bar extra + window), ad-hoc signed, no `.xcodeproj`. |

## 1. Product & UX

**Shape.** Menu-bar extra (always present) + one main window (opened from the menu; Dock icon only while the window is
open). Quitting the app stops the server gracefully. Light/dark and accent follow the system.

**States** (single source: `GET /admin/status.state`; `stopped`/`starting`/`error(exit)` are derived by the GUI from the process):

| State | Meaning | Menu-bar glyph / line | Actions |
|---|---|---|---|
| `stopped` | no server process | hollow dot · "Server stopped" | Start |
| `starting` | process spawned, port not yet bound (<1 s) | spinner | Stop |
| `unloaded` | listening, model not in memory (`reason`: `startup` \| `idle` \| `manual`) | half dot · "Idle — model unloaded (loads on next request)" | Load, Stop |
| `loading` | model loading (~5.5–6 s; without a warm-start snapshot the first tokens are slower instead) | progress ring · "Loading: restore arena 62%" | Stop |
| `ready` | loaded, no request | solid dot · "Ready · unloads in 12:40" | Unload, Restart, Stop |
| `busy` | `queued n` / `prefill 3 200/20 480 tok` / `generating 412 tok · 74 tok/s` | pulsing dot + tok/s | Cancel request, Stop |
| `unloading` / `stopping` | snapshot save + teardown (~0.3 s) | spinner | — |
| `error` | sticky until dismissed: port busy, weights missing, load failed, crash (exit code/signal) | red triangle + reason | Fix… / Retry / Show log |

**Menu-bar popover.** Status line; `Port 6366`; the two base URLs with copy buttons — OpenAI `http://127.0.0.1:6366/v1`,
Anthropic `http://127.0.0.1:6366`; Start/Stop/Restart; Load/Unload; reasoning-effort picker (low/high/max); context
preset; idle countdown; Open Window; Quit.

**Window tabs.** Dashboard (state, URLs, memory bar vs 64 GB: dense / arena / KV / other, last request: prompt, cached,
generated tokens, TTFT, tok/s) · Model · Sampling · Clients · Logs · Advanced (see §6).

**Load progress.** Phase text from the engine's load marks (`ws_open`, `bind_weights`, `restore_wait`, `make_resident`,
`tokenizer`; REPORT-startup.md) pushed over `/admin/events`; bar position = elapsed / last measured load time (persisted).

**Notifications** (each toggleable): unexpected exit/crash, load failure, port in use, arena clamped by the engine's
memory guard, idle unload (off by default). **Launch at login**: off by default (`SMAppService.mainApp`); a login launch
starts the server *lazy* (listening, model unloaded) so 30 GB is not claimed at login.

## 2. Architecture / process model

```
NemoEngine.app (SwiftUI, ~50 MB)                     nemo serve (C++, the only process that maps the model)
  ServerProcess  ── spawn, stdout/stderr pipes ──▶     acceptor thread ─▶ connection threads (parse, auth, admin, SSE write)
  AdminClient    ── HTTP /admin/* (token) ──────▶                           │ job queue (FIFO, depth 4)
  ConfigStore    ── config.json ───────────────▶       engine thread ◀──────┘ owns NemoModel, tokenizer, template, KV
clients (Hermes, OpenCode, pi, omp, Claude Code, curl) ── HTTP 127.0.0.1:6366 ─▶ same listener
```

| Option | Streaming latency | Memory ownership | Verdict |
|---|---|---|---|
| **(a) `nemo serve` in the engine process** | one `send()` per decode step from the engine thread; tens of µs on a 13.2 ms step | one process holds everything; KV/prefix cache local | **Chosen.** No second runtime; headless use (`nemo serve`) works without the GUI; reuses `load()`, `Generator`, diag log, signal/crash protocol. |
| (b) separate proxy process ↔ engine over pipes | extra hop + framing | fine | Rejected: the chat REPL takes one stdin line = one user turn, so multi-message histories, tools and per-request sampling need a new IPC protocol anyway — that protocol *is* an API server, built twice. |
| (b′) HTTP server inside the Swift app, engine child over JSON lines | extra hop | fine | Rejected: quitting the GUI kills the API; no headless mode; template/token logic leaks across IPC. |
| (c) embedded scripting runtime (Python/JS) | GIL / bridge jitter | fine | Rejected: large dependency against a std-only C++17 repo; packaging burden. |
| (d) engine linked into the app (one process) | best | UI process owns ~30 GB; UI crash = model crash | Rejected: no isolation, ObjC++ bridging, no headless. |

**HTTP core.** Hand-rolled HTTP/1.1 (`src/server/http.{hpp,cpp}`, est. 700 lines): keep-alive, `Content-Length` and
chunked request bodies, `Expect: 100-continue`, chunked responses for SSE, `TCP_NODELAY`, no TLS, no HTTP/2. A full JSON
parser/serializer is new (`src/server/json.hpp`; `json_min.hpp` only covers the manifest subset).

**Threads.** Connection threads never touch the model. The engine thread writes SSE frames into a bounded per-connection
buffer (1 MB) with non-blocking sends, so a slow client cannot stall decode; overflow or `EPIPE`/`POLLHUP` = disconnect.

**Single in-flight generation.** Jobs queue FIFO. Queue full → OpenAI `429 rate_limit_exceeded`, Anthropic `529
overloaded_error`, both with `retry-after: 5`. Queued streaming requests get their headers and keep-alives immediately.

**Supervision (GUI side).** `Process` with an argument array (no shell). The server prints one JSON line per lifecycle
event on stdout (`{"ev":"listening","host":"127.0.0.1","port":6366,"pid":…}`) and keeps the existing exit protocol
(last stdout line = summary JSON; exit 0 ok, 1 error, 2 usage, 130 interrupted, 128+N crash; new: **3 = port in use**).
The GUI then follows `/admin/events` (SSE) with a 1 Hz `/admin/status` poll as fallback; three missed polls with a live
pid = "unresponsive" badge (never auto-kill mid-generation). Unexpected exit → `error` + notification + "Restart";
optional auto-restart with backoff (2 s, 10 s, then stop).

**Port in use.** `bind` fails with `EADDRINUSE` → exit 3. GUI shows the owner (`lsof -nP -iTCP:<port> -sTCP:LISTEN`) and
offers "Use next free port" (updates every snippet). No silent fallback by default: client configs hard-code the port.

**Only one model in memory.** (1) GUI single-instance check; (2) the server takes `flock` on
`~/Library/Application Support/NemoEngine/server.lock`; (3) while a model is loaded it holds the repo's real-run lock
`~/nemo-engine/.realrun.lockdir` (`tools/realrun_lock.sh` convention) so agent benchmarks and the app never both map
~30 GB; if the lock is held, load fails fast with the owner string (see Q5).

**Shutdown.** SIGTERM/SIGINT/`POST /admin/shutdown`: stop accepting, cancel the in-flight generation at the next step
boundary (terminal SSE event sent), save the arena snapshot, tear down, exit 0. This deliberately differs from `chat`,
which skips the save on interrupt (`main.cpp:1677`): for a server SIGTERM is the normal stop. A second signal exits
immediately (existing `on_stop`). GUI escalation: SIGTERM → 10 s → SIGKILL.

**Logging.** Existing JSONL diag log (`nemo-diag-v1`) to `~/Library/Logs/NemoEngine/engine-YYYYMMDD.jsonl`. In serve
mode per-step `token` events drop to `debug` (they flush per step today) and a new `request` event (info) records id,
API, model string, prompt/cached/generated tokens, TTFT, tok/s, finish reason. stderr (warn/error mirror) is captured
by the GUI. Prompt text is never logged unless "Log prompts" (debug aid) is on; keys never.

## 3. Auto-idle

- **Timer.** `idle.minutes` (0 = never, default 15, range 1–720). Starts when the queue is empty and the last
  generation finished (or load completed). `/admin/*`, `/health`, `/v1/models`, `count_tokens` do not reset it and never
  trigger a load. Never fires while a request is active or queued. `/admin/status.idle.unload_at` drives the countdown.
- **Unload** (engine thread): `save_arena_snapshot()` → destroy `NemoModel` (backend first: MTLBuffers, 24 GiB arena, KV
  mmaps) → destroy `WeightStore` (munmap). This is the explicit teardown `main.cpp:1711` already runs at exit (measured
  0.25–0.31 s). Tokenizer + chat template stay loaded (small), so `count_tokens` works while unloaded. The process and
  socket stay up. dense.bin/experts.bin pages remain in the OS page cache as reclaimable memory, which speeds the reload.
  Acceptance: `phys_footprint` < 500 MB after unload, stable over 10 load/unload cycles.
- **Fallback if in-process teardown leaks** (Metal driver residue, heap fragmentation): `execv` self with the
  listening fd inherited (`serve --listen-fd N`). The kernel keeps the socket bound and queues connections across the
  exec, and the address space is guaranteed clean. Build only if the acceptance above fails.
- **Reload.** A generation request while `unloaded` with `idle.autoload = true` starts a load and **blocks that request**
  (chosen over 503 because clients such as Claude Code do not all retry politely). Streaming: headers and first frame go
  out at once, then keep-alives every 2 s (Anthropic `ping` events; OpenAI SSE comment `: loading`). Non-streaming: the
  response simply arrives ~6 s later. `autoload = false` ("manual load"): `503` + `retry-after: 5`, message "model
  unloaded — load it from the NemoEngine menu". Load failure while requests wait → they get 503, state `error`.
- **Warm-start interplay.** Snapshot saved at unload, at shutdown, and at most every 60 s after a request
  (`--arena-warm-interval`). By default, reload reads the hottest half of the saved experts. The Advanced
  setting accepts 0–100%. It applies on reload and leaves runtime arena capacity unchanged.
- **What is lost.** KV/prefix cache. The first request after a reload pays full prefill (~3 ms/token: 512 tok ≈ 1.5–1.9
  s, a 20K-token agent prompt ≈ 1 min). The setting's help text says so; heavy agent users should pick 30–60 min.
  Opt-in since perf-prefix-persist (item 7c): `model.advanced.prefix_persist` writes each slot's prefix cache (ids,
  KV/indexer/GDP/MTP rows, rollback snapshot, splice record; ~5.3 KB/token + 63 MB) at unload and restores it after
  the reload, so the resumed conversation skips the re-prefill (docs/serve-api.md §9,
  docs/reports/REPORT-perf-prefix-persist.md). Default off until the parent's real-weight validation.
- **Memory pressure.** GUI listens for `.critical` memory pressure and, when idle, unloads early (toggle, default on):
  the arena collapses to ~0.3 tok/s under pressure anyway (REPORT-arena.md). Since perf2-pressure-guard the server
  acts on the same key by itself (headless `nemo serve` included): while the model is ready and nothing is active,
  queued or pending it samples `kern.memorystatus_vm_pressure_level` every 2 s, and 3 consecutive `critical` samples
  unload it through the idle-unload path (reason `pressure`, prefix caches persisted when enabled; autoload reloads).
  A request is never interrupted (docs/serve-api.md §9, docs/reports/REPORT-perf2-pressure-guard.md).
- **Start mode.** `idle.load_on_start`: `eager` (manual Start: load immediately) / `lazy` (always used at login).

## 4. Settings model

Tiers: **live** (next request), **reload** (model reload ~6 s, KV lost; GUI shows "Reload to apply"), **restart**
(server process restart). `nemo serve` accepts every existing common flag with the same name plus `--host`, `--port`,
`--config`, `--idle-min`, `--autoload on|off`, `--queue N`, `--listen-fd`; precedence: flags > config file > defaults.

| Setting (`config.json` key) | Type / range | App default | Engine knob (CLI default) | Tier |
|---|---|---|---|---|
| `network.port` | 1024–65535 | 6366 | new `--port` | restart |
| `network.host` | `127.0.0.1` (LAN bind only under Advanced + API key) | 127.0.0.1 | new `--host` | restart |
| `network.api_key` | on/off; secret in Keychain | off | env `NEMO_API_KEY` (never argv/config) | restart |
| `network.cors_origins` | list | `[]` (no CORS headers) | new | live |
| `network.max_body_mb` / `queue_depth` | 1–512 / 0–16 | 64 / 4 | new | live |
| `model.weights_dir` | dir with `dense.bin experts.bin manifest.json params.json tekken.json` | `~/nemo-engine/weights` | `--weights-dir` (required) | reload |
| `model.backend` | `metal` \| `cpu` | **metal** | `--backend` (**cpu**) | reload |
| `model.ctx` | 2 048–1 048 576; presets 8K/32K/128K/256K/512K/1M/custom | **1 048 576 (1M)** | `--ctx` (8192) | reload |
| `model.arena_mb` | `auto` \| `auto-max` \| 8 192–38 912 (perf-arena-automax; 38 GiB = one MTLBuffer) | `auto-max` (headroom clamp; `auto` = ≤24 GiB rule below) | `--arena-mb` (24576) | reload |
| `model.memory_target_gb` / `model.memory_reserve_gb` | 0 or 8–1 024 / 4–16 (auto-max request target, extended-clamp reserve) | 0 / 6 | `--memory-target-gb` / `--memory-reserve-gb` | reload |
| `model.dense` / `model.lm_head` | `int8` \| `bf16` | int8 / int8 | `--dense` / `--lm-head` (int8 / int8) | reload |
| `model.spec` | `off` \| `auto` \| `mtp` \| `lookup` | off | `--spec` (off) | reload |
| `model.chunk` | 16–256 | 64 | `--chunk` (64) | reload |
| `model.warm_start` | bool | on | `--arena-warm on\|off` (on) | reload |
| `model.slots` | 1–2 (P4) | 1 | `EngineConfig::n_slots` (CLI hard-codes 1, `main.cpp:744`) | reload |
| `gen.temperature` | 0–2 (0 = greedy) | 1.0 | `--temp` (1.0) | live |
| `gen.top_p` / `gen.min_p` | (0,1] / [0,1) | 1.0 / 0.005 | `--top-p` / `--min-p` | live |
| `gen.seed` | `null` (random per request) \| u64 | null | `--seed` (1234) | live |
| `gen.max_tokens_default` | 1–ctx | 4096 | `--max-tokens` (512, chat only) | live |
| `gen.stop` | ≤ 8 strings | `[]` | none — host-side (§5.4) | live |
| `gen.sampling_policy` | `client` (request overrides defaults) \| `force` (ignore client values) | client | — | live |
| `reasoning.default` | `low` \| `high` \| `max` | high | `--reasoning-effort` (high) → `[MODEL_SETTINGS]` | live |
| `reasoning.policy` | `client` \| `force` | client | — | live |
| `reasoning.expose` | `separate` \| `inline` \| `hidden` | separate | — | live |
| `reasoning.history` | `splice` (re-insert the server's stored `[THINK]` tokens for the last assistant turn → prefix-cache hit) \| `verbatim` | splice | — (§10.3) | live |
| `idle.minutes` / `autoload` / `load_on_start` / `on_memory_pressure` | 0–720 / bool / eager\|lazy / bool | 15 / true / eager / true | new `--idle-min`, `--autoload` | live |
| `app.*` | launch_at_login, start_server_on_launch, notifications, log_level (`warn\|info\|debug`), log_retention_days, log_prompts | false, true, …, info, 7, false | `--log-level`, `--log-file` | live / restart |
| `app.updates.*` (§11, P5) | check `off\|launch\|daily`, channel `releases\|main`, auto_download, skipped_version (sha / tag \| null) | launch, **main** (v1), false, null | — (GUI-side; the server validates + keeps them) | restart |

**Advanced (collapsed, all reload):** `--io-threads` (4) · `--no-prefetch` · `--prefetch-depth` (1) · `--prefetch-width`
(0) · `--dense-skip` (`router`) · `--dense-warm-threads` (8) · `--resident-at-load` (on) · `--sw-dense` (multi) ·
`--mma-dense` (16) · `--mma-xs` (off) · `--spec-depth` (0 → auto 6 / lookup 3 / mtp 1) · `--lookup-ngram` (3) /
`--lookup-min-ngram` (2) · `--mtp2-thresh` (0.6) / `--mtp2-q2-thresh` (0.35) · `--arena-warm-file`
(`~/.cache/nemo-engine/arena-warmstart.bin`, shared with the CLI; the manifest hash makes that safe) ·
`--arena-warm-interval` (60) · `--arena-restore-pct` (50, hottest saved entries) · `--kernels-dir` · `--tekken` · `--stall-factor` (3) · `--arena-policy` (lru; slru =
segmented LRU, REPORT-perf-arena-slru.md) · `--arena-slru-protected` (0.67) · `--prefix-persist` (on; keep the
prefix cache across idle / pressure unloads, spec off) ·
`--prefix-persist-file` · `--prefix-checkpoints` (4; message-boundary GDP checkpoints, `spec` off or auto,
REPORT-perf-prefix-ckpt.md / REPORT-perf2-ckpt-auto.md) ·
`--prefix-spill` (on; long prefix caches spilled to disk across slot reuse, spec off, REPORT-perf2-prefix-spill.md) ·
`--prefix-spill-file` · `--prefix-spill-min-tokens` (1024) ·
`--prefetch-vote` (0 = every predicted expert) · `--prefetch-vote-min-n` (16) · `--prefetch-top-b` (0 = no cap) ·
`--prefetch-budget` (0 = off; most-voted-first, ≤ B reads per MoE layer per prefill forward,
REPORT-perf2-prefetch-budget.md) · `--prefetch-first-moe` (off) · `--demote-unused-prefetch` (on, `--spec auto`
included) · `--mtp-append` (key `mtp_append_kv_only`, false = `full`; true = `kv`) ·
`--prefill-block` (1024, 0 = off; long prompts run layer by layer over blocks of ≤ N tokens, REPORT-prefill-block.md) ·
`--mma-experts` (16, 0 = off; prefill experts on the GPU tensor units: faster, not bitwise the SIMD kernels) ·
`--mma-experts-xs` (off, config only) ·
`--mma-dense-small` (0 = off, 1–16 enables small-batch Metal projections below the regular dense threshold).
The [measured opt-in combination](reports/REPORT-spec-verify.md) uses expert threshold 5 and small-batch
dense threshold 6. Both can change logits and sampled output on draft checks and short prompt tails.
The prefetch knobs are IO
scheduling only (logits bitwise equal); their defaults are the pre-A/B behaviour.
**Not exposed** (diagnostics): `--lm-head-check`, `--dense-check`, `--logits-dump/-ref`, `--mtp-probe`, `--io-nocache`,
`--no-demand-request`, `--expert-waves`, `--grouped-experts`, `--tiled-dense`, `--dense-wide`, `--kernel-events`.
Help-text drift fixed in `main.cpp`: `--prefetch-width` now says "default 0"; `--demote-unused-prefetch` takes
`on|off` (default on; perf2-prefetch-budget added the off switch).

**Context window and memory (shown live in the Model tab).** Per token and slot the engine reserves KV 8 DSA layers ×
528 B = 4 224 B + indexer 8 × 132 B = 1 056 B = **5 280 B/token**, plus the MTP-head cache 660 B only when spec ≠ off
(5 940 B), plus the GDP store (31.65 MB per slot; + the prefix-bank slot with spec `auto`; + `prefix_checkpoints` states
per slot with spec off); KV is anonymous mmap, so it only becomes resident as the context fills, but the engine's guards
count the full reservation. The GUI uses these constants before the first load and the engine's own
`kv_bytes_per_token` / `planned_bytes` afterwards. `arena = auto` applies the measured 60 % rule (28 GiB arena = 64 %
collapsed to 0.3 tok/s) and is now resolved by the engine at load (`auto_arena_bytes`, `model.cpp`; perf2-budget-exact):
`arena = min(24 GiB, floor(0.60 × RAM − GPU dense − planned caches − prefill staging))`, floor 8 GiB, where GPU dense is
what the GPU reads for `model.dense` / `model.lm_head` (int8 ≈ 4.8 GB, bf16 ≈ 14.8 GiB), not dense.bin's 12.7 GiB; the
engine's legacy load-time clamp (`avail − planned − staging − 6 GiB`) still applies on top and the GUI surfaces
"clamped to X" from `/admin/status`. Prefill staging is the engine's exact `prefill_staging_bound` (0.353 GiB at
chunk 64 from 256K up; 0.516 / 0.844 GiB at chunk 128 / 256; + 0.249 GiB with `prefill_block` 2048), mirrored by `StagingBound` in `MemoryEstimator.swift`.

| Preset | KV caches reserved | Auto arena | Planned set (guard math) | Cold prefill of a full window (lower bound, extrapolated from 512-token runs) |
|---|---|---|---|---|
| 8K | 0.04 GiB | 24 GiB | 28.6 GiB (44.6 %) | ~25 s |
| 32K | 0.16 GiB | 24 GiB | 28.7 GiB | ~1.7 min |
| 128K | 0.64 GiB | 24 GiB | 29.2 GiB | ~7 min |
| 256K | 1.29 GiB | 24 GiB | 29.8 GiB | ~14 min |
| 512K | 2.58 GiB | 24 GiB | 31.1 GiB | ~27 min |
| **1M (default)** | 5.16 GiB | 24 GiB | 33.7 GiB (52.6 %) | ~55 min |

Defaults: int8 dense + int8 head, 1 slot, spec off, chunk 64 (planned set = GPU dense + arena + KV + GDP). With spec
`auto` the auto arena stays 24 GiB through 1M; 2 slots give 23 GiB (spec off) / 21 GiB (spec auto) at 1M; bf16 dense
gives 20 / 18 GiB at 512K / 1M. Validation: red if planned > 60 % of RAM with a manual arena (1M + bf16 + 24 GiB =
68.8 %); amber if `auto` had to go below 16 GiB (32 GB Macs from 128K, 40 GB Macs at 1M).
Caveats shown in the UI: contexts beyond a few thousand tokens have not been run on real weights yet, and int8 `idx_k`
was only validated below 2 048 tokens (round 2) — Advanced offers `--dense-skip router,idx_k` for long contexts.

**Arena policy auto-max (perf-arena-automax, docs/serve-api.md "Arena memory policy").** The Model tab's arena
picker offers *Automatic (60 % rule, ≤ 24 GiB)* — the default above, unchanged —, *Use available memory up to 38 GiB
(auto-max)* and *Manual* (8 192–38 912 MiB). auto-max (and any manual value above 24 576) is clamped by the engine at
load to `available − planned caches (KV + indexer + GDP store + MTP when spec is on) − prefill staging
(`prefill_staging_bound`, above) − reserve` (`model.memory_reserve_gb`, default 6), never above 38 GiB (Metal's single-buffer limit, `maxBufferLength`
38.88 GiB) and never below 2 GiB (the load fails instead). The estimator mirrors the engine: dense counts what the GPU
reads for `model.dense` (int8 ≈ 4.8 GB, bf16 ≈ 14.8 GiB with its FP8 copies and head), the staging bound is
added, and the "GPU-bound" line is compared with Metal's working-set ceiling (0.81 × RAM before a load,
51.84 GiB on the 64 GB M5 Max; `/admin/status.memory.recommended_working_set` afterwards). Only when GPU-bound exceeds
that ceiling does the GUI show the `sudo sysctl iogpu.wired_limit_mb=49152` hint (a session-only ceiling, resets on
reboot; leave ≥ 10 GiB for macOS) — on the 64 GB Mac no safe budget needs it. Apps opened after a load can still push a
large arena out of RAM (decode collapse); the GUI's critical-pressure unload stays the safety net.

**Config file** `~/Library/Application Support/NemoEngine/config.json` (written atomically by the GUI, read by
`nemo serve --config`; unknown keys preserved; `version` bumps run a migration in `NemoKit`; secrets live in Keychain):

```json
{ "version": 1,
  "network": { "host": "127.0.0.1", "port": 6366, "api_key_enabled": false, "cors_origins": [], "max_body_mb": 64, "queue_depth": 4 },
  "model": { "weights_dir": "~/nemo-engine/weights", "backend": "metal", "ctx": 1048576, "arena_mb": "auto-max",
             "memory_target_gb": 0, "memory_reserve_gb": 6,
             "dense": "int8", "lm_head": "int8", "spec": "off", "chunk": 64, "warm_start": true, "slots": 1,
             "aliases": ["mistral-5-nano", "nemo"], "accept_any_model_name": true,
             "advanced": { "io_threads": 4, "prefetch": true, "prefetch_depth": 1, "prefetch_width": 0, "dense_skip": "router,idx_k",
                           "prefix_persist": true, "prefix_persist_file": "", "prefix_checkpoints": 4,
                           "prefix_spill": true, "prefix_spill_file": "", "prefix_spill_min_tokens": 1024 } },
  "gen": { "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "seed": null, "max_tokens_default": 4096, "stop": [],
           "sampling_policy": "client" },
  "reasoning": { "default": "high", "policy": "client", "expose": "separate" },
  "tools": { "enabled": true },
  "idle": { "minutes": 15, "autoload": true, "load_on_start": "eager", "on_memory_pressure": true },
  "app": { "launch_at_login": false, "start_server_on_launch": true, "log_level": "info", "log_retention_days": 7,
           "log_prompts": false, "notifications": { "crash": true, "load_failed": true, "port_busy": true, "clamped": true, "idle_unload": false },
           "updates": { "check": "launch", "channel": "main", "auto_download": false, "skipped_version": null } } }
```

## 5. HTTP API

Common: JSON UTF-8; auth (when enabled) accepts `Authorization: Bearer <key>` **or** `x-api-key: <key>`; when disabled
any/no key is accepted (clients always send a dummy). Every response carries `x-request-id`. Unknown JSON fields are
ignored. Unsupported-but-harmless parameters (`top_k`, `frequency_penalty`, `presence_penalty`, `logit_bias`, `logprobs`,
`user`, `metadata`, `cache_control`, `service_tier`, `context_management`, `parallel_tool_calls`) are accepted and
ignored, listed in an `x-nemo-ignored` response header. `GET /health` → `{"status":"ok","state":"ready"}` (no auth).

**Model names.** Canonical `nemochonk-nano`; aliases `mistral-5-nano`, `nemo`, plus user aliases. With
`accept_any_model_name` (default on) any string (`gpt-4o`, `claude-sonnet-4-5`, …) maps to the one model and is echoed
back unchanged; off → 404 `model_not_found`.

### 5.1 OpenAI-compatible

`GET /v1/models` (also served for Anthropic clients; one superset shape satisfies both):

```json
{"object":"list","has_more":false,"first_id":"nemochonk-nano","last_id":"nemo","data":[
 {"id":"nemochonk-nano","object":"model","type":"model","created":1766016000,"created_at":"2026-12-18T00:00:00Z",
  "owned_by":"nemo-engine","display_name":"NemoChonk Nano 95B-A7B","context_window":131072}]}
```

`POST /v1/chat/completions`

| Field | Handling |
|---|---|
| `model` | see above |
| `messages[]` | roles `system`, `developer` (= system), `user`, `assistant` (`content`, `reasoning_content`, `tool_calls`), `tool` (`tool_call_id`). `content` string or array of `{type:"text"}` parts. `{type:"image_url"}` parts → 400 `unsupported_content` until the `vision` branch lands (the array shape is reserved; `Chunk::image` exists in the template). Mid-conversation system messages are kept in place (the template does not hoist). A trailing assistant message is a prefix (`Message.prefix`). |
| `temperature`, `top_p`, `seed` | per-request `SamplerParams` / seed; `min_p` accepted as an extension. `temperature: 0` = greedy (sampler step 2). |
| `max_tokens` / `max_completion_tokens` | either; default `gen.max_tokens_default`; clamped to remaining context |
| `stop` | string or ≤ 8 strings, host-side |
| `reasoning_effort` | `none`/`minimal`/`low` → `low`; `medium`/`high` → `high`; `xhigh`/`max` → `max`. The model cannot switch thinking off; the template only knows low/high/max. |
| `stream`, `stream_options.include_usage` | SSE below |
| `tools`, `tool_choice` | P2. `tool_choice`: `auto` honoured, `none` drops the tools, `required`/named → 400 (no constrained decoding). P1: non-empty `tools` → 400 `tools_not_supported`. |
| `response_format` | `json_schema` → template `json_schema` setting; `json_object` → schema `{"type": "object"}`. Prompt-level only, **not enforced** (no grammar sampling in the engine). |
| `n` > 1 | 400. Embeddings, audio, `/v1/responses`: 404. |

Non-streaming response: `{"id":"chatcmpl-…","object":"chat.completion","created":…,"model":"<as requested>","choices":[{"index":0,
"message":{"role":"assistant","content":"…","reasoning_content":"…","tool_calls":[…]},"finish_reason":"stop"}],"usage":{"prompt_tokens":P,
"completion_tokens":C,"total_tokens":P+C,"prompt_tokens_details":{"cached_tokens":R},"completion_tokens_details":{"reasoning_tokens":T}},
"x_nemo":{"ttft_ms":…,"prefill_tok_s":…,"decode_tok_s":…}}`

Streaming (`Content-Type: text/event-stream`, one frame per decode step, which may carry several tokens under `--spec`):

```
data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1766090000,"model":"nemochonk-nano","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}

data: {…,"choices":[{"index":0,"delta":{"reasoning_content":"The user asks"},"finish_reason":null}]}
data: {…,"choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}
data: {…,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_ab12cd34e","type":"function","function":{"name":"read_file","arguments":""}}]},"finish_reason":null}]}
data: {…,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"path\": \"a.txt\"}"}}]},"finish_reason":null}]}
data: {…,"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}
data: {…,"choices":[],"usage":{…}}          ← only with stream_options.include_usage
data: [DONE]
```

`finish_reason`: EOS → `stop`; stop string → `stop`; `max_tokens` or context full → `length`; tool call → `tool_calls`.
Keep-alive during load/queue/prefill: comment frame `: prefill 12800/20480` every 5 s. Errors: HTTP status +
`{"error":{"message":"…","type":"invalid_request_error","param":null,"code":"context_length_exceeded"}}`; mid-stream:
`data: {"error":{…}}` then close. Codes used: 400 `invalid_request_error`, 401 `invalid_api_key`, 404 `model_not_found`,
413, 429 `rate_limit_exceeded`, 500 `server_error`, 503 `model_not_loaded`.

`POST /v1/completions` — raw prompt (BOS + `tok.encode(prompt)`, no template), same sampling/stop/stream fields,
`text_completion` shapes. Cheap to add; it is also the parity path against `nemo bench --prompt-file`.

### 5.2 Anthropic-compatible

`POST /v1/messages` (query strings such as `?beta=true` and the `anthropic-version` / `anthropic-beta` headers are accepted and ignored)

| Field | Handling |
|---|---|
| `max_tokens` | required (400 if missing), clamped to remaining context |
| `system` | string or text blocks → one system message (blocks joined with `\n\n`). Claude Code's per-request attribution line in the system prompt would defeat prefix reuse: disabled client-side with `CLAUDE_CODE_ATTRIBUTION_HEADER=0`; a server-side strip of that block is a P2 item once its exact form is confirmed. |
| `messages[]` | `user` / `assistant`, plus `system` entries in place (Claude Code sends them for unrecognised model ids; the template keeps mid-conversation system messages); content string or blocks: `text`; `thinking` (→ template think chunk; `redacted_thinking` dropped); `tool_use` (→ `ToolCall`); `tool_result` (→ tool message, text parts joined; `is_error` prefixes `Error: `); `image`/`document` → 400 until vision. Trailing assistant message = prefill (`prefix`). |
| `temperature`, `top_p`, `stop_sequences` | as OpenAI; `top_k` ignored |
| `thinking`, `output_config.effort` | `effort`: `low` → low, `medium`/`high` → high, `xhigh`/`max` → max. Else `thinking.budget_tokens`: < 4 096 → low, < 32 000 → high, else max. `thinking` absent or `disabled`: effort `low`, thinking text **not** returned (its tokens still count as output). `adaptive` without effort → `reasoning.default`. |
| `tools`, `tool_choice` | P2: `{name, description, input_schema}` → Mistral function tool; `auto` honoured, `none` drops tools, `any`/`tool` → 400. Server-side tools (`web_search_*` etc.) are dropped. |
| `stream` | SSE below |

Non-streaming: `{"id":"msg_…","type":"message","role":"assistant","model":"<as requested>","content":[{"type":"thinking","thinking":"…",
"signature":"nemo:1:<id>"},{"type":"text","text":"…"},{"type":"tool_use","id":"toolu_…","name":"…","input":{…}}],"stop_reason":"end_turn",
"stop_sequence":null,"usage":{"input_tokens":P−R,"output_tokens":C,"cache_read_input_tokens":R,"cache_creation_input_tokens":0}}`.
`stop_reason`: EOS → `end_turn`; `max_tokens`/context full → `max_tokens`; stop string → `stop_sequence` (+ the matched string); tool call → `tool_use`.

Streaming event order (each frame is `event: <type>\ndata: <json>\n\n`):

```
message_start        {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"…","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":25,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":1}}}
ping                 {"type":"ping"}                                  ← also every 5 s during load / queue / prefill
content_block_start  {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}
content_block_delta  {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"…"}}
content_block_delta  {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"nemo:1:<id>"}}
content_block_stop   {"type":"content_block_stop","index":0}
content_block_start  {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}
content_block_delta  {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hello"}}
content_block_stop   {"type":"content_block_stop","index":1}
content_block_start  {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_ab12","name":"read_file","input":{}}}
content_block_delta  {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"path\": \"a.txt\"}"}}
content_block_stop   {"type":"content_block_stop","index":2}
message_delta        {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":15}}
message_stop         {"type":"message_stop"}
```

Errors: `{"type":"error","error":{"type":"invalid_request_error","message":"…"},"request_id":"…"}` with 400
`invalid_request_error`, 401 `authentication_error`, 404 `not_found_error`, 413 `request_too_large`, 429
`rate_limit_error`, 500 `api_error`, 529 `overloaded_error`; mid-stream as `event: error`. Retryable errors carry
`retry-after: <integer ≤ 60>` and `x-should-retry: true`. Context overflow is a 400 with the message
`prompt is too long: N tokens > M maximum` (confirm in P2 that this is the wording Claude Code matches to compact).

`POST /v1/messages/count_tokens` → `{"input_tokens": N}` — renders the template and counts; needs only the tokenizer,
so it works while unloaded and never triggers a load.

**Claude Code minimum** (env and call list in §7): streaming `POST /v1/messages` matched on the path (it appends
`?beta=true`) with `tools` and `tool_use`/`tool_result` round-trips, `system` as blocks, adaptive `thinking` +
`output_config.effort`, silent tolerance for `cache_control`/`context_management`/`metadata`/beta fields (it only
self-heals on Anthropic's exact rejection wording, so ignoring is safer than rejecting), `stream:false` for its
fallback path, and a bearer **or** `x-api-key` header. `count_tokens`, `/v1/models` and `HEAD /api/hello` are optional
(all three are served). Without tool calling Claude Code can only chat.

### 5.3 Admin API (GUI only)

Same listener under `/admin/*` — one port to supervise, and the GUI needs the public listener's state anyway. Because
"localhost only" does not stop a web page from POSTing to `127.0.0.1`, admin requires `x-nemo-admin: <token>` (random
per launch, passed GUI → server in env `NEMO_ADMIN_TOKEN`), and every endpoint rejects requests whose `Host` is not
`127.0.0.1`/`localhost` or that carry an `Origin` not in `cors_origins` (DNS-rebinding / CSRF guard).

| Endpoint | Purpose |
|---|---|
| `GET /admin/status` | snapshot (below) |
| `GET /admin/events` | SSE: `state`, `load_phase`, `request_start/progress/end`, `warn`, `log` |
| `GET` / `PUT /admin/config` | PUT validates the whole document; answers `{"applied":[…],"needs_reload":[…],"needs_restart":[…],"errors":[{"key","message"}]}` |
| `POST /admin/load` · `/unload` · `/reload` · `/shutdown` | lifecycle. `unload` / `reload` on a busy engine drain: 202 `draining`, act after the work in flight (perf2-reload-drain); `?force=1` / `{"force":true}` cancels it and acts at once |
| `POST /admin/cancel` · `/admin/reset-cache` | abort the active generation · drop KV (`reset(slot)`) |
| `GET /admin/logs?tail=N` | last N lines of the in-memory ring (2 000 lines) |

```json
{"state":"busy","reason":null,"pid":4242,"uptime_s":5121,"build":"396a93b","listen":{"host":"127.0.0.1","port":6366},
 "model":{"loaded":true,"id":"nemochonk-nano","ctx":131072,"backend":"metal","spec":"off","load_ms":5830,"warm":{"ok":true,"restored":7086}},
 "memory":{"footprint":31200000000,"rss":41600000000,"dense":13660000000,"arena_capacity":25769803776,"arena_used":23683792896,
           "arena_clamped":false,"kv_used":84300000,"kv_reserved":778567680,"hw_memsize":68719476736},
 "cache":{"slot0_tokens":20480},"idle":{"minutes":15,"unload_at":null},"queue":{"depth":0,"max":4},
 "request":{"id":"req_9","api":"anthropic","phase":"generating","prompt_tokens":20480,"cached_tokens":20112,"generated":412,"tok_s":74.1},
 "totals":{"requests":37,"generated_tokens":51234,"errors":0},"config_pending":{"needs_reload":["model.ctx"]}}
```

### 5.4 Engine mapping

1. **Request → prompt.** Build `chat::Request{messages, tools_json, reasoning_effort, json_schema}` and call
   `ChatTemplate::encode(rq, generation=true)`. There is no generation-prompt suffix: nothing follows the last `[/INST]`
   and the model opens `[THINK]` itself. Empty assistant messages are dropped (the template rejects them);
   `std::invalid_argument` from the template → 400. `tools_json` and tool-call arguments must be in Python
   `json.dumps` form (`", "` / `": "`, `ensure_ascii=False`, client key order) — a canonicalizer in
   `src/server/pyjson.hpp`, pinned by golden strings generated from mistral-common v2.0.0rc1 (the exact tool dict
   layout, e.g. a `strict` key, must come from that oracle, not from memory).
2. **Capacity.** `prompt + 9` (= `kMaxDraft + 1`) `≥ ctx` → 400 context overflow; no silent truncation. Otherwise
   `max_tokens = min(requested, ctx − prompt − 9)`, ending with `length`/`max_tokens` if hit.
3. **Prefix reuse** (plain decode only): keep `cached` = ids forwarded into the slot, as `main.cpp:1130`.
   (A) new prompt strictly extends `cached` → prefill only the tail. (B) otherwise, if it shares at least the previous
   prompt: `truncate(slot, prev_prompt_len)` + `restore_gdp(slot)` from a `snapshot_gdp` taken right after the previous
   prefill (the scratch snapshot slot is free when spec is off; the logits at that point are kept too, for a plain
   regenerate), then prefill the rest. (C) otherwise `reset(slot)` and prefill everything. B covers regenerate,
   cancelled replies, stop-string cuts, and clients that drop or re-tokenize the assistant's reasoning — GDP state
   cannot be truncated, so without B each of those is a full re-prefill. B is a new use of existing primitives and needs
   a synthetic-weight bitwise test (rollback + prefill logits == fresh prefill logits).
   *Update (perf-prefix-auto):* `--spec auto` takes the same A / B / C paths. Its speculative verify overwrites the
   scratch snapshot slot every drafted step, so B uses a third GDP bank (`snapshot_prefix` / `restore_prefix`, +30.2
   MiB per slot, allocated only for serve + auto) that also keeps the last hidden state; the MTP head's KV rows are
   truncated to the reuse point and only the new tail's rows are appended (`AutoSession::start(prompt, first, reuse)`).
   A slot whose MTP rows do not cover the cached prefix (filled by plain / mtp / lookup) starts auto cold.
   Auto reuses in-memory prefixes and checkpoints while the model is loaded. It disables disk persistence
   and spill, so reloading the model requires a fresh prefill. Only `mtp` and `lookup` reset on every request.
   The default remains `off`.
4. **Sampling.** A fresh `Sampler{SamplerParams, seed}` per request (the engine has no global sampler state; `Generator`
   builds one from `Opts`). Seed: request `seed`, else `gen.seed`, else random.
5. **Decode loop.** `prefill()` → sample → `decode_step()` per token; a sampled token is inspected **before** it is
   forwarded, so a stop match or EOS leaves the slot in a reusable state. Output state machine on ids (looked up by
   name): `[THINK]`…`[/THINK]` → reasoning channel (the only two non-control specials); `[TOOL_CALLS]` name `[ARGS]` json
   (repeated) → tool calls with server-made ids (`call_<9 alnum>` / `toolu_<id>`); other control tokens dropped; EOS ends.
   Tool arguments are streamed raw; if they are not valid JSON at the end, streaming passes them through and
   non-streaming Anthropic (which needs an object) returns 500 `api_error` so the client retries.
6. **Text.** `token_bytes()` can end mid-UTF-8 character → incremental assembler holds incomplete bytes. The engine has
   no string stops: matching runs on decoded text with a hold-back of `max(len(stop)) − 1` bytes; the stop text is not emitted.
7. **Usage.** `prompt_tokens` = encoded ids; cached = reused prefix; completion = sampled tokens incl. reasoning and
   tool-call tokens (EOS excluded); reasoning tokens counted separately.
8. **Cancel.** Client disconnect (`EPIPE`, `POLLHUP` polled each step) or `/admin/cancel` sets a flag checked per decode
   step and, through the tracer's stop hook (`Tracer::set_stop`, forward boundaries ≈ every 64-token chunk ≈ 0.2 s),
   during prefill. KV stays consistent, so the next request can still reuse or roll back. The partial prefill is kept
   (spec `off` and `auto`; `auto` aligns the MTP rows with the KV) and logged with its prompt / path / prefill time /
   forwarded tokens and the cancel reason (`client`, `admin`, `unload`, `shutdown`, `overflow`); see serve-api.md §7.
9. **Side requests.** Agents interleave small calls (titles, summaries) that evict the single slot's cache. P4 adds
   `model.slots = 2` (longest-prefix match, else LRU); each slot reserves a full KV window, so it is offered up to 256K.

## 6. GUI implementation plan

**Layout and build** (no `.xcodeproj`, no generated project; `open gui/Package.swift` works for Xcode debugging):

```
gui/Package.swift                    swift-tools 6.0, platforms [.macOS(.v15)], no third-party packages
gui/Sources/NemoKit/                 Config.swift (Codable + migration) · Validation.swift · MemoryEstimator.swift ·
                                     EngineArgs.swift · ServerProcess.swift · AdminClient.swift · Snippets.swift · Keychain.swift
gui/Sources/NemoEngineApp/           App.swift (MenuBarExtra + Window) · AppModel.swift (@Observable) · Views/{Dashboard,Model,
                                     Sampling,Clients,Logs,Advanced,MenuContent}.swift
gui/Tests/NemoKitTests/              config round-trip, validation, memory table, args, snippets
gui/Resources/{Info.plist,AppIcon.icns}
scripts/build_gui.sh                 make -f tests/diag.mk nemo → swift build -c release --package-path gui → assemble → codesign
```

`build/NemoEngine.app/Contents/`: `MacOS/NemoEngine` (GUI), `Helpers/nemo` (engine), `Resources/kernels/**.metal`
(the Metal backend compiles kernel sources at start from `<root>/kernels`, so the bundle passes
`--kernels-dir …/Contents/Resources`), `Info.plist` (`CFBundleIdentifier local.nemo.engine`, `LSUIElement = true`,
`LSMinimumSystemVersion 15.0`). Ad-hoc signature: `codesign --force --deep -s - build/NemoEngine.app`. Headless checks
that work on this Mac: `swift build --package-path gui` and `swift test --package-path gui` (Swift 6.4.4 / Xcode 27.3).
The root Makefile stays untouched; the engine target stays in `tests/diag.mk` (add `src/server/*.cpp` to `DIAG_CORE`).

**Process management.** `ServerProcess` resolves the engine (`Advanced → engine path`, else bundle `Helpers/nemo`),
builds argv from config (`serve --config <path> --kernels-dir <res>`), passes secrets by environment, pipes
stdout/stderr into the log store, parses lifecycle lines, exposes an `AsyncStream` of states. Terminate: SIGTERM → 10 s →
SIGKILL. App single instance via `NSRunningApplication`; on launch, an orphaned server holding `server.lock` is adopted
(its port is read from the lock file) or stopped.

**Views.** *Dashboard* — state card, URL rows with copy, memory bar, live request, counters. *Model* — weights folder
(picker + presence check of the five files; the GUI never parses them), context presets with the live memory table,
arena (auto/manual + guard), dense/lm-head, spec, warm start, idle policy, Load/Unload/Reload. *Sampling* —
temperature/top-p/min-p sliders with numeric fields, seed, max tokens, stop strings, reasoning effort + policy +
exposure, "force server sampling". *Clients* — per-client cards (§7) rendered from the live port/key/model/ctx, copy
button, "Test" (GUI sends a 1-token request). *Logs* — tail of stderr + request events, level filter, Reveal in Finder.
*Advanced* — collapsed engine knobs, network (API key, CORS, LAN bind), engine path, real-run lock, log prompts.

**Validation and errors.** Inline, before start: port range/in use (trial `bind`), weights dir incomplete, planned
memory over the 60 % line, LAN bind without API key (blocked), ctx not in range. Server-side `PUT /admin/config` is the
authority; its `errors[]` map onto fields. Each `error` state names the cause and one primary fix.

**Accessibility.** Standard SwiftUI controls, labels on every control and on the status glyph (state is never colour
alone), Dynamic Type-safe layout, full keyboard navigation, VoiceOver announcement on state change, Reduce Motion
honoured for the pulsing glyph.

**Testing.** Unit (`swift test`): config codec/migration, validation, memory estimator vs the table in §4, argv builder
(no flag that `main.cpp` lacks), snippet goldens. Integration: `tests/test_serve.py` drives `build/nemo serve` against
the synthetic weights of `tests/diag_synth.cpp` (the `tests/test_diag.py` fixture; never real weights) with `curl` /
`urllib`. GUI smoke: `scripts/build_gui.sh --check` builds, launches the app against a stub server, asserts the state
transitions via the accessibility tree.

## 7. Client wiring appendix

The Clients tab renders these with the live port, key, model id and context window. Placeholders: `<port>`, `<token>`
(any non-empty string while the API key is off). Formats for Hermes, OpenCode, pi and omp match the working local-server
entries already on this Mac (read-only inspection, no values copied); Claude Code follows its gateway docs
(code.claude.com/docs/en/llm-gateway, /env-vars, checked 2026-12-18).

| Client | API used | Needs tools | Notes |
|---|---|---|---|
| Hermes Agent | OpenAI chat | yes | rejects context < 64 000 at startup; honours `Retry-After` |
| OpenCode | OpenAI chat | yes | set `chunkTimeout` high and `timeout: false` for long prefills |
| pi / omp | OpenAI chat (`openai-completions`) | yes | pi needs a dummy `apiKey`; omp accepts `auth: none` |
| Claude Code | Anthropic messages | yes, in practice | streaming + `tool_use`; Anthropic documents non-Claude models behind a gateway as unsupported |

Before P2 (no tools) all five can only hold plain conversations; `curl` and chat UIs work from P1.

**Hermes Agent** — `~/.hermes/config.yaml`:

```yaml
model:
  default: nemochonk-nano
  provider: nemo
  base_url: http://127.0.0.1:<port>/v1
  api_mode: chat_completions
  api_key: <token>
providers:
  nemo:
    api: http://127.0.0.1:<port>/v1
    name: NemoEngine (local)
    transport: chat_completions
    default_model: nemochonk-nano
    context_length: 131072
    api_key: <token>
    discover_models: false
    models:
      nemochonk-nano: { context_length: 131072, supports_vision: false, supports_reasoning: true }
```

**OpenCode** — `~/.config/opencode/opencode.json` (the `provider`/`npm`/`options` shape in use here; newer docs rename
these to `providers`/`package`/`settings` — follow whichever the installed version accepts):

```json
{ "$schema": "https://opencode.ai/config.json",
  "model": "nemo/nemochonk-nano",
  "provider": { "nemo": {
    "name": "NemoEngine (local)", "npm": "@ai-sdk/openai-compatible",
    "options": { "baseURL": "http://127.0.0.1:<port>/v1", "apiKey": "<token>", "chunkTimeout": 900000, "timeout": false },
    "models": { "nemochonk-nano": { "name": "NemoChonk Nano", "limit": { "context": 131072, "output": 8192 },
      "modalities": { "input": ["text"], "output": ["text"] }, "reasoning": true, "temperature": true, "tool_call": true } } } } }
```

**pi** — `~/.pi/agent/models.json`:

```json
{ "providers": { "nemo": {
    "baseUrl": "http://127.0.0.1:<port>/v1", "api": "openai-completions", "apiKey": "<token>",
    "models": [ { "id": "nemochonk-nano", "name": "NemoChonk Nano (local)", "reasoning": true,
      "thinkingLevelMap": { "off": "low", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max" },
      "input": ["text"], "contextWindow": 131072, "maxTokens": 8192 } ] } } }
```

**omp** — `~/.omp/agent/models.yml`, then `modelRoles.default: nemo/nemochonk-nano` in `~/.omp/agent/config.yml`:

```yaml
providers:
  nemo:
    baseUrl: http://127.0.0.1:<port>/v1
    api: openai-completions
    auth: none                 # with the API key on: remove this line and add `apiKey: <token>`
    compat:
      supportsMidConversationSystem: true
    models:
      - id: nemochonk-nano
        name: NemoChonk Nano (local)
        reasoning: true
        input: [text]
        contextWindow: 131072
        maxTokens: 8192
```

**Claude Code** — a shell function keeps the override out of normal sessions (the same keys also work in the `env`
block of a settings file, but in `~/.claude/settings.json` they would redirect every session). Base URL has no `/v1`:

```bash
nemo-claude() {
  ANTHROPIC_BASE_URL="http://127.0.0.1:<port>" ANTHROPIC_AUTH_TOKEN="<token>" \
  ANTHROPIC_MODEL="nemochonk-nano" ANTHROPIC_DEFAULT_OPUS_MODEL="nemochonk-nano" \
  ANTHROPIC_DEFAULT_SONNET_MODEL="nemochonk-nano" ANTHROPIC_DEFAULT_HAIKU_MODEL="nemochonk-nano" \
  CLAUDE_CODE_SUBAGENT_MODEL="nemochonk-nano" \
  CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072 CLAUDE_CODE_MAX_OUTPUT_TOKENS=8192 \
  CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1 CLAUDE_CODE_ATTRIBUTION_HEADER=0 \
  claude "$@"
}
```

- `ANTHROPIC_AUTH_TOKEN` is sent as `Authorization: Bearer`, `ANTHROPIC_API_KEY` as `x-api-key`; the server accepts both.
- Pin every alias and the subagent model: background calls (titles, summaries) otherwise go wherever the alias points.
- `CLAUDE_CODE_MAX_CONTEXT_TOKENS` must equal `model.ctx`: for an unrecognised model id Claude Code assumes a 1M
  window. It only takes effect for ids that do not start with `claude-`, one reason the canonical id is `nemochonk-nano`.
- What it calls: `POST /v1/messages?beta=true` (streaming; a non-streaming fallback exists, 300 s per attempt),
  `POST /v1/messages/count_tokens` (optional; falls back to a character estimate), `HEAD /api/hello` (warm-up probe; the
  server answers 200), and `GET /v1/models` only with `CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1` (it then keeps only
  ids containing `claude`/`anthropic`, so discovery is not used).
- Timing: `API_TIMEOUT_MS` (600 s) bounds the wait for response *headers*, which the server sends at once; the stream
  idle watchdog is 300 s, covered by 5 s pings. Retries: up to 10 with backoff on 5xx/529/429; `retry-after` is honoured
  as integer seconds (above 60 it gives up), `x-should-retry` is read.

**curl**:

```bash
curl -N http://127.0.0.1:<port>/v1/chat/completions -H 'content-type: application/json' -H 'authorization: Bearer <token>' \
  -d '{"model":"nemochonk-nano","stream":true,"reasoning_effort":"low","messages":[{"role":"user","content":"Why is the sky blue?"}]}'
curl -N http://127.0.0.1:<port>/v1/messages -H 'content-type: application/json' -H 'x-api-key: <token>' -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"nemochonk-nano","max_tokens":512,"stream":true,"messages":[{"role":"user","content":"Why is the sky blue?"}]}'
curl http://127.0.0.1:<port>/v1/models
```

## 8. Security & robustness

- Bind `127.0.0.1` only; LAN bind requires an API key. Admin token + `Host`/`Origin` checks (§5.3). No CORS headers unless origins are listed.
- No shell anywhere: the GUI spawns with argv arrays; the server never executes anything derived from a request.
- Limits: header 64 KB, body `max_body_mb` (413), ≤ 64 connections, ≤ 4 queued jobs, JSON depth 64, 30 s read timeout
  for an incomplete request, no idle timeout on an active SSE stream.
- Keep-alives every 5 s during load, queue and prefill (§5.1/§5.2): long prompts take seconds to minutes before the
  first token and agent clients have request/idle timeouts (Claude Code: 300 s stream-idle watchdog; OpenCode: 15 min
  between chunks by default). Non-streaming requests cannot be kept alive (Claude Code's non-streaming fallback allows
  300 s per attempt, i.e. roughly a 90K-token cold prompt) — the Clients tab recommends streaming and long timeouts.
- Secrets: API key in Keychain, handed over by env; never in argv, config.json, logs or `/admin/status`. Logs redact
  `authorization` / `x-api-key`; prompt bodies are logged only with the debug toggle.
- Signals: existing handlers kept (crash record + summary line on SIGSEGV/SIGBUS/…; `SIGPIPE` ignored). Graceful stop
  saves the warm-start snapshot (§2). Crash → GUI shows signal + phase from the crash summary line.
- Memory safety net: the engine's arena clamp and 60 %/85 % warnings surface as GUI warnings; load refuses to start if
  another holder has the real-run lock.
- Model output is untrusted text: the GUI renders logs as plain text only.

## 9. Milestones

| Phase | Scope | New / touched files | Acceptance | Effort |
|---|---|---|---|---|
| **P0** engine host | Move `Engine`, `load()`, `Generator`, summary from `main.cpp` into a shared unit; no behaviour change; thread-safe load-phase callback | `src/app/engine_host.{hpp,cpp}`, `src/main.cpp` | all existing suites green (metal 20/20, orchestrator 17/17, diag 12/12 + san 7/7, router 29/29, kvsam 19/19); real-weight greedy chat hash `8883d582bf69e34c` unchanged (user-run, locked) | 0.5–1 d |
| **P1** `nemo serve` + OpenAI | HTTP core, JSON, SSE, queue, cancel, `/health`, `/admin/*`, `/v1/models`, `/v1/chat/completions` (no tools), `/v1/completions`, reasoning split, UTF-8/stop handling, prefix reuse A + B | `src/server/{http,json,sse,api_openai,admin,session,textstream}.{hpp,cpp}`, `tests/serve.mk`, `tests/test_serve.cpp`, `tests/test_serve.py`, `tests/run_serve.sh` | unit: mappers, SSE framing, UTF-8 splitter, stop hold-back; integration on synthetic weights: `curl` chat with `temperature 0` returns the same token ids as `nemo chat --temp 0`; reuse B bitwise test; ASan/UBSan build clean; real weights (user): greedy transcript hash equals `nemo chat`, 16K-token prompt smoke | 4–5 d |
| **P2** Anthropic + tools | `/v1/messages` (+stream), `count_tokens`, tools on both APIs (canonicalizer, tool-call parser), effort/thinking mapping, `response_format` | `src/server/{api_anthropic,pyjson,toolparse}.{hpp,cpp}`, goldens in `tests/` | golden prompt strings vs mistral-common for tools/tool calls/results; event-sequence tests; Claude Code + OpenCode smoke: one tool round-trip each (user-run) | 3–4 d |
| **P3** GUI | App, process control, settings, Clients tab, logs | `gui/**`, `scripts/build_gui.sh` | `swift test` green; headless build; start/stop/restart, port-busy and missing-weights flows against a stub server; manual pass on real weights | 4–5 d |
| **P4** idle + hardening | auto-idle, in-process unload/reload (or exec fallback), limits/timeouts/auth, launch at login, memory-pressure unload, 2 slots, wiring docs | `src/server/*`, `gui/**`, `docs/client-wiring.md` | 10 load/unload cycles: footprint < 500 MB unloaded, greedy hash stable after each reload; fuzzed HTTP parser under ASan; idle unload → request → reload → answer, end to end | 3 d |
| P5 (later) | spec sessions resuming a cached prefix, KV persistence across unload, vision content parts; **in-app updates** (§11) | engine, `gui/**`, `scripts/` | — | — |

## 10. Answers from Razvan (2026-12-18) — accepted decisions

1. **Default context window: 1M** (`model.ctx = 1 048 576`). At 1M the auto arena stays at 24 GiB (int8 dense; 19 GiB before perf2-budget-exact counted the GPU-read dense set and the exact staging bound) and the planned set is 33.7 GiB (52.6 % of 64 GB) — within the guard. Long-context real-weight validation (16K–1M) is still a gap: a real-weight long-prompt smoke belongs to the acceptance gates (parent-run), and `--dense-skip router,idx_k` stays available in Advanced for long contexts.
2. **Tool calling: yes, P2** on both APIs as designed. Primary targets are the OpenAI-style agents (Hermes, OpenCode, pi, omp); Claude Code is best-effort ("works when the model cooperates").
3. **Reasoning in history: prefer cache hits — splice the server's own reasoning tokens back.** Add `reasoning.history` (`splice` default | `verbatim`). The session layer remembers the thinking token ids it generated for the last assistant turn it produced; when the next request's history contains that assistant message *without* its reasoning (or without a thinking block), the server re-renders the stored `[THINK]…[/THINK]` before the visible text so the prompt is a strict extension of the cached prefix (reuse path A instead of B). If the client supplies its own thinking/reasoning content that differs, honour the client (path B rollback still applies). Never leak stored reasoning to a different conversation: match on the full prior prompt + response text.
4. **Quit:** the app quits the server too — unload the model (save the warm-start snapshot), stop `nemo serve`, exit. No background daemon in v1.
5. **Real-run lock explained + decision.** `tools/realrun_lock.sh` is a development-time mkdir mutex in `tools/` that the benchmark scripts and agent children use so that two real-weight engine processes never load the model at once on this 64 GB Mac. It is irrelevant in normal use (nothing else holds it); it only matters while *development* benchmarks run in worktrees. Decision: the server takes the lock while a model is loaded (`model.respect_dev_lock`, default **on**, toggle in Advanced) so a dev bench started while the app has the model loaded waits instead of colliding at ~60 GB; idle unload releases it. Toggle off if it ever gets in the way.
6. **Naming confirmed:** port 6366, app "NemoEngine", bundle id `local.nemo.engine`, canonical model id `nemochonk-nano`.

## 11. Updates (requested 2026-12-18, after the GUI exists — P5)

Requirement (voice note): since the project now lives on GitHub (public `zyfvhcfh87-rgb/nemo-engine`), the app must have **Check for Updates** and **Install updates + restart** — for anyone who builds or downloads it. Deferred until the GUI (P3) is working; recorded here so the build embeds the version info from day one.

- **Version identity.** `scripts/build_gui.sh` embeds a `VERSION` string (semver tag, `0.x.y`) and the git commit (`git rev-parse --short HEAD`, plus `-dirty`) into the app's `Info.plist` (`CFBundleShortVersionString`, `NemoBuildCommit`) and into `nemo serve`'s `/admin/status.build` (already there). The server binary and the app are one bundle, so one update moves both.
- **Check.** `GET https://api.github.com/repos/zyfvhcfh87-rgb/nemo-engine/releases/latest` when releases exist; otherwise `GET …/commits/main` + compare against the embedded commit (dev/source mode). UI: "Check for Updates…" in the app menu + a status row in Dashboard; optional automatic check (off / on launch / daily, default **on launch**, cheap GET, no telemetry), system notification when something new is available. Show: current vs available version/commit, date, commit titles (or release notes), size. Errors are silent unless the user clicked "Check Now".
- **Install — two modes** (decided at runtime from how the app was built):
  1. **Release bundle** (preferred for sharing): download `NemoEngine-<ver>.zip` (and `.sha256`) from the GitHub Release asset; verify the checksum; stop the server (graceful: save arena snapshot, unload), quit the app, replace `NemoEngine.app` via a small helper (rename old → new → delete old on next launch), relaunch. Ad-hoc signatures mean Gatekeeper quarantine is the only gate; do not remove quarantine flags silently.
  2. **Source checkout** (dev, e.g. built in `~/nemo-engine/gui`): only when the app was launched from a git worktree with a clean tree and `origin` = the canonical repo. Flow: show `git fetch` result (behind N commits), require a clean tree, `git pull --ff-only`, run `scripts/build_gui.sh` (streams build log in a sheet), on success stop server + relaunch app; on build failure keep the old app and show the tail of the log. Never run `git` or the build script on a dirty tree; never force.
- **Restart.** "Update & Restart" = stop server gracefully → install → re-exec app (`NSWorkspace` open new bundle) → if the server was loaded before, start it again (unloaded if it was idle-unloaded). A "Later" button defers; skipping a version hides that badge until the next version.
- **Security.** Only `https://api.github.com` / `https://github.com/zyfvhcfh87-rgb/nemo-engine` / `https://objects.githubusercontent.com` release assets; no arbitrary URLs, no auto-run of scripts from network content. Config toggle `app.updates.channel`: `releases` (default: only tagged releases) | `main` (commits; shows a "dev build" badge). Update check failures never block startup.
- **Settings (`app.updates`):** `check` (`off|launch|daily`, default `launch`), `channel` (`releases|main`), `auto_download` (false), `skipped_version` (null).
- **Acceptance.** Fake repo / local HTTP fixture: newer commit → badge + sheet; "Update & Restart" on a clean source checkout pulls, rebuilds, relaunches, server answers `/health` after; dirty tree refused with a clear message; checksum mismatch aborts; offline → silent.
- **Status (P5, branch `p5`):** v1 implemented as decided below — check (both channels), skip, schedule, source-checkout
  Update & Restart / Rebuild & Restart; release-bundle install and `auto_download` stay designed only. See REPORT-p5.md.
- **Decision (Razvan, 2026-12-18):** v1 is **source-checkout mode only** (build from source; "Update & Restart" = `git pull --ff-only` + `scripts/build_gui.sh` + relaunch). Prebuilt `NemoEngine` GitHub Releases are deferred to a later phase; the release-bundle install path stays designed but is not implemented in v1. `app.updates.channel` defaults to `main` for v1 (source mode tracks `main` commits, with a dev-build badge); `releases` becomes the default once releases exist.
