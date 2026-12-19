# REPORT-p4 — `nemo serve` P4 (server side): auto-idle, server.lock, dev lock, advanced config, 2 KV slots, fuzz

Branch `p4a` off main `f5f579e`. Design: `docs/design-gui-app.md` §2, §3, §4, §5.3, §8, §9 P4, §10.3–10.5.
Builds on P1 (`REPORT-serve.md`) and P2 (`REPORT-p2.md`). The GUI half of P4 was built on branch `p4-gui` at the
same time and reached main (`9dda13b`) before this branch was done; the contracts in §3 are what it consumes.

Commits on `p4a`:
- `1c4280d` the P4 server work, on the `f5f579e` base. Its own GUI check passes there (§5.1).
- `0d95a58` merge of main `18895fd` (P4 GUI side): conflict resolution only (§10).
- a follow-up integration commit: the GUI's 2-slot arena estimate, `docs/serve-api.md`, README, this report (§10).

So `git merge p4a` on main (still at `18895fd`) is a fast-forward, and the combined tree was tested end to end.

All tests use SYNTHETIC models only (`tests/orch_synth.hpp`, `build/diag_synth cpu|metal`). Nothing opens
`weights/**`, a real `tekken.json` / `params.json` / `manifest.json`, or `~/Downloads/**`. The real-weight
acceptance runs are parent-run (§7). The test harnesses also never touch the app's `server.lock` or the repo's
`~/nemo-engine/.realrun.lockdir`: every spawned server gets private paths through `NEMO_LOCK_FILE` /
`NEMO_DEV_LOCK_DIR`.

## 1. File map

New

| File | What |
|---|---|
| `src/server/locks.{hpp,cpp}` | `ServerLock`: the single-instance `flock` on `server.lock`, atomic JSON writes, stale takeover, release only if the file is ours. `DevLock`: the `tools/realrun_lock.sh` lockdir protocol, non-blocking, with dead-pid stale takeover and an async-signal-safe cleanup. Also the default paths, `server_lock_json`, `dev_lock_owner_line` and `owner_pid`. |
| `tests/fuzz_serve.py` | Black-box HTTP fuzzer: deterministic per-worker seeds, a fixed time budget, an optional macOS `leaks` check. |
| `tests/run_fuzz.sh` | Runs the unit fuzz (`test_serve_san fuzz`), then `fuzz_serve.py` against `nemo_san` (20 s), then a leak check (6 s of traffic against a `get-task-allow`-signed `nemo`, then `leaks`). |
| `tools/idle_cycles.sh` | Parent-run real-weight acceptance: 10 unload/load cycles, then idle unload → stream → reload, then `--devlock`. Has `--dry-run`. |

Changed

| File | Change |
|---|---|
| `src/server/core.{hpp,cpp}` | Idle timer, autoload (reload-on-request), dev-lock acquire/release around loads, `do_unload(reason)`, load-failure fan-out to waiting requests, an autoload backoff in `error`, `status.idle` / `status.dev_lock` / `model.slots` / `cache.slots[]`, diag events `idle_unload` / `model_load` / `dev_lock`. Test aid: env `NEMO_TEST_LOAD_DELAY_MS`. |
| `src/server/serve.cpp` | Takes `server.lock` before the tokenizer and bind; exit 4 when held. Rewrites the lock JSON with the bound port. Streams waiting for a load get `: loading` (OpenAI) or `ping` (Anthropic) every ≤ 2 s. The 503 for a not-loaded model comes from `Core::not_loaded_error`. The splice now tries every slot's record. Installs the signal hook. |
| `src/server/config.{hpp,cpp}` | Every `model.advanced.*` key the GUI writes, plus `model.slots` and `model.respect_dev_lock`: validation, mapping to `app::Opts`, round-trip in `config_json`, tiers. Cross-key rules (`check_cross`). Flags `--slots`, `--respect-dev-lock`, `--dev-lock-dir`, `--lock-file`, and fractional `--idle-min`. Lock paths resolve as flag > env > default. `auto_arena_mb(…, slots)`. |
| `src/server/session.{hpp,cpp}` | N KV slots: per-slot cached ids, embeddings and rollback snapshot (swapped into `app::Engine`), per-slot splice records, routing (longest reusable prefix, else LRU), `slot_info`, `reset_all`, `reset_slots`. `build_chat_prompt` over several records. |
| `src/app/engine_host.{hpp,cpp}` | `Engine::n_slots` / `Engine::slot`: every former hard-coded slot 0 in the Generator / `reset_cache` / `load` / `unload` now uses the active slot; `kv_bytes` sums the slots. `g_signal_exit_hook` runs on a second stop signal and in the crash handler. |
| `src/diag/log.hpp` | Event table documents `idle_unload`, `model_load` and `dev_lock`. |
| `tests/test_serve.cpp` | 5 new unit tests: `config_p4`, `locks`, `core_idle`, `slots`, `fuzz`. |
| `tests/test_serve.py` | 7 new integration tests: `t_idle`, `t_autoload_off`, `t_lazy_autoload`, `t_server_lock`, `t_dev_lock`, `t_config_advanced`, `t_slots`. Per-server private lock paths, `--only`. `t_lifecycle` / `t_lazy_and_cli` pin `--autoload off` because they assert the P1 503-until-load contract. |
| `tests/run_serve.sh` | New mode `fuzz` (runs `tests/run_fuzz.sh`); `all` = opt + san + fuzz. |
| `tests/diag.mk` | Adds `locks.cpp` and `-DNEMO_VERSION` (read from `VERSION`). |
| `tests/serve_perf.py`, `tests/gui_smoke.sh` | Private `NEMO_LOCK_FILE` / `NEMO_DEV_LOCK_DIR` for the servers they spawn. `gui_smoke.sh` is shared with `p4-gui`: a 3-line `export` after its `mkdir`. |
| `gui/**` (after the merge, §10) | `EngineArgs.serveFlags` knows `--slots`, `--respect-dev-lock`, `--dev-lock-dir`, `--lock-file`. The `config.cpp` key regexes in `ConfigTests` / `EngineArgsTests` accept digits (`mtp2_thresh`). Smoke: the P4 tier check allows `network.port` in `needs_restart`; the lazy case pins `--autoload off`. `MemoryEstimator.autoArenaMB(ctx:slots:)` subtracts one window per slot, like the server. |
| `docs/serve-api.md`, `README.md` | The P4a-owned rows: idle / autoload, status `idle` / `dev_lock` / `cache.slots` / reasons, exit 4, `server.lock`, dev lock, `model.slots`, `model.respect_dev_lock`, all 20 `model.advanced.*` rows, env vars. README links this report. |

The root `Makefile` is untouched.

## 2. Conformance (design §9 P4, server side)

| P4 item | Status |
|---|---|
| Auto-idle timer (§3) | **done.** Start, reset and never-fire rules exactly as §3 (contract 1 below). |
| In-process unload / reload (§3) | **done.** `app::unload`: snapshot → model → weight store; tokenizer + template stay. The `execv` fallback is **not built**: §3 says to build it only if the < 500 MB acceptance fails, and that is a parent-run measurement (`tools/idle_cycles.sh`). |
| Reload-on-request (§3) | **done.** Streaming requests get headers plus `: loading` / `ping` every ≤ 2 s; non-streaming requests wait. A load failure answers the waiting requests with 503 and sets state `error`. With autoload off: 503 `model_not_loaded` + `retry-after: 5`. |
| Warm-start interplay (§3) | **done.** Snapshot at unload (idle / manual) and at shutdown, plus the existing `--arena-warm-interval` saves between requests (decision 2 in §6). |
| Start mode `idle.load_on_start` | **done.** Lazy start listens immediately in state `unloaded`, reason `startup`. |
| Single instance (§2) | **done.** `server.lock` flock, exit 4 (contract 2). |
| Dev lock (§8, §10.5) | **done.** `model.respect_dev_lock` (contract 3). |
| Limits / timeouts / auth | From P1. Hardened by fuzzing; the fuzz found no new defects (§5). |
| 2 slots (§5.4.9) | **done** (contract 5). |
| Fuzzed HTTP parser under ASan | **done.** Unit fuzz + black-box fuzz under ASan/UBSan, plus a `leaks` check (contract 6). |
| Advanced settings applied (§4) | **done.** PUT + reload applies every `model.advanced.*` key (contract 4). |
| 10 cycles < 500 MB, hash stable; idle → request → reload → answer on real weights | Tool ready (`tools/idle_cycles.sh`). Synthetic run: 20/20 PASS. Real weights: **parent-run** (§7). |
| Launch at login, memory-pressure unload, GUI surfaces | `p4-gui` branch. The server side of memory pressure is `POST /admin/unload`. |
| `docs/client-wiring.md` | Not part of this server task. |

## 3. Contracts as implemented

### 1. Auto-idle + autoload

- **Settings**
  - Flags: `--idle-min N` and `--autoload on|off`.
  - Config: `idle.minutes` (integer 0–720, default 15, 0 = off), `idle.autoload` (default true) and `idle.load_on_start` (`eager` | `lazy`). All three are **live tier**: a PUT re-arms the timer at once.
- **Sub-minute idle for tests.** `--idle-min` also accepts a fraction ≥ 0.016 (≈ 1 s), flag only. The config key stays an integer (the GUI decodes it as `Int`), and `config_json` echoes a fraction as a JSON double. There is no env var.
- **When the timer runs**
  - It is armed when a load completes with nothing queued, and when a job ends with an empty queue.
  - Only job admission disarms it. `/admin/*`, `/health`, `/v1/models` and `count_tokens` never reach the job path, so they neither reset it nor load.
  - The engine thread takes the idle decision under the mutex that guards admission. It requires state `ready`, an empty queue, no active job and no pending load/unload/reset, and it sets state `unloading` in the same critical section, so no request can slip in between.
- **On expiry**
  - Save the arena snapshot, unless the snapshot is already current (§6 decision 2).
  - `app::unload` destroys the model and the weight store; the tokenizer and template stay.
  - Release the dev lock and reset the slots.
  - Emit diag `idle_unload {idle_s, minutes, unload_ms, snapshot: saved|current|failed|off}`.
  - State becomes `unloaded`, reason `idle`. The bus publishes `state` events, and stdout gets the lifecycle line.
- **`/admin/status.idle`**:
  `{"minutes": <ceil int>, "seconds": <exact>, "autoload": bool, "load_on_start": "eager|lazy", "unload_at": <unix seconds int> | null, "timer": "active" | "off"}`.
  - `unload_at` is non-null only while the model is loaded and idle; it is ceil(now + remaining).
  - `timer` is `"off"` exactly when the period is 0.
- **Autoload** (autoload on). A generation request admitted while `unloaded`, `unloading`, or `error` (after a failed load) is queued and sets `want_load` (trigger `request`).
  - The `--queue` limit treats "nothing active, nothing queued" as idle, so the first request is always admitted.
  - Streams get their headers immediately. OpenAI streams send the role chunk, then `: loading` comments; Anthropic streams send `message_start`, then `ping` events. The interval is min(keep-alive, 2 s) while waiting for a load.
  - Non-streaming requests wait.
  - The diag event `model_load {trigger, ms, slots, waiting}` records each load.
  - **Load failure:** every waiting request gets 503 `model load failed: <error>` (a stream gets its error frame) and the state becomes `error`.
  - **In `error`**, autoload retries at most once per 5 s. Inside that window a request gets 503 at once, with the error and "the next request retries the load in N s".
- **Autoload off:** 503 `model_not_loaded`, `retry-after: 5`, message "model unloaded: load it from the NemoEngine menu or POST /admin/load (idle.autoload is off)". Anthropic shape: `api_error` + `x-should-retry`.

### 2. `server.lock`

- **Path:** `~/Library/Application Support/NemoEngine/server.lock` (directory created 0700). Overrides: `--lock-file` > env `NEMO_LOCK_FILE` > default.
- **Lock:** `flock(LOCK_EX|LOCK_NB)` for the whole process lifetime, taken right after the log opens (before the tokenizer and bind), so a second instance fails fast.
- **Contents** (mode 0600; keys in this order; `build` is an extra key):
  ```json
  {"pid":12345,"host":"127.0.0.1","port":6366,"started_at":1797635000,"version":"0.1.0","admin_token":"<NEMO_ADMIN_TOKEN or \"\">","build":"f5f579e"}
  ```
  - Written once with the configured port, then rewritten with the bound port (`--port 0` → the real one).
  - **Atomic:** a complete temp file is flocked, then `rename`d over the path, so readers only ever see a whole JSON. The lock moves to the new inode. `acquire` re-checks that the inode it locked is the one the path names, so a contender never wins on a replaced file.
- **Held by a live process:** exit code **4**. stderr: `nemo serve: another nemo serve is running (pid N, port P; lock PATH)`. Summary `{"status":"error","exit_code":4}`. `--help` lists exit code 4.
- **Stale:** a file nobody flocks (crash / SIGKILL) is simply taken over. Tested with SIGKILL, followed by a new server that takes it over.
- **Clean exit** (SIGTERM / `POST /admin/shutdown`): the file is removed only while the path still names our inode.

### 3. Dev lock (`model.respect_dev_lock`, default on)

- **Settings:** flag `--respect-dev-lock on|off`. Lockdir `~/nemo-engine/.realrun.lockdir`, overridden by `--dev-lock-dir` > env `NEMO_DEV_LOCK_DIR`.
- **Acquire:** taken right before each load with `mkdir` + `owner`, using the `realrun_lock.sh` format: `HH:MM:SS pid=N nemo serve (port P)`.
- **Release:** at unload (idle / manual / force), at shutdown, and by an async-signal-safe hook (`unlink` + `rmdir`) on a second stop signal or a crash.
- **Non-blocking:** an existing lockdir fails the load at once with state `error`, reason `dev_lock`. `model.error` reads:
  `dev lock held by '<owner line>' (<dir>): a development real-weight run is using the memory; load again when it is done (model.respect_dev_lock)`.
  The diag event `dev_lock {action: acquired|released|refused, dir, owner}` records each step.
- **Stale:** an owner line whose `pid=N` is dead is taken over. `realrun_lock.sh` itself has no such detection (§7 risk).
- **Never removes someone else's lockdir.** Release only deletes it when the owner file is still our line.
- **`/admin/status.dev_lock`:** `{"respect": bool, "held": bool, "owner": "<line>" | null, "path": "<lockdir>"}` (the `{held, path, owner}` shape `p4-gui` decodes). `owner` is our line while held, else the foreign owner from the last refusal. The diag event keeps the key `dir`.

### 4. `model.advanced.*` (and `model.slots`, `model.respect_dev_lock`)

Every key `gui/Sources/NemoKit/Config.swift` writes is read, validated and mapped to `app::Opts`. All of them are **reload tier** except `tekken`, which is **restart tier** because the tokenizer and template load once. PUT followed by `/admin/unload` + `/admin/load` applies them, and `GET /admin/config` round-trips them. Floats use their shortest form: `0.6`, not `0.6000000238`.

| Key | Range / values | Engine option |
|---|---|---|
| `io_threads` | 0–64 | `io_threads` |
| `prefetch` | bool | `prefetch` |
| `prefetch_depth` | 1–2 | `prefetch_depth` |
| `prefetch_width` | 0–512 | `prefetch_width` |
| `dense_skip` | string | `dense_skip` |
| `dense_warm_threads` | 0–64 | `warm_threads` |
| `resident_at_load` | bool | `resident_at_load` |
| `sw_dense` | off / multi / all | `sw_dense` |
| `mma_dense` | 0–65536 (0 = off) | `mma_dense` |
| `mma_xs` | bool | `mma_xs` |
| `spec_depth` | 0–`kMaxDraft` (0 = auto); `spec: mtp` needs ≤ 3 | `spec_depth` |
| `lookup_ngram` | 1–64, ≥ `lookup_min_ngram` | `lookup_ngram` |
| `lookup_min_ngram` | 1–64 | `lookup_min_ngram` |
| `mtp2_thresh` | 0–1 | `mtp2_thresh` |
| `mtp2_q2_thresh` | 0–1 | `mtp2_q2_thresh` |
| `arena_warm_file` | path; `""` = startup value | `arena_warm_file` |
| `arena_warm_interval` | 0–86400 s | `arena_warm_interval` |
| `kernels_dir` | path; `""` = startup value | `kernels_dir` |
| `tekken` | path; `""` = startup value (restart tier) | `tekken` |
| `stall_factor` | 1–1000 | `stall_factor` |
| `model.slots` | 1–2; 2 needs `ctx` ≤ 262144 | `EngineConfig::n_slots` |
| `model.respect_dev_lock` | bool | dev lock |

- **Path knobs:** `""` means the **startup value**: the flag given on the command line, else the engine default. So the GUI's `""` never clobbers the bundle's `--kernels-dir` on a reload, and `config_json` writes `""` back while the value is the startup one. `~` is expanded.
- **Cross-key rules** (`check_cross`) apply to PUT, and to the config file after the flags, so a file `slots: 2` combined with `--ctx 8192` is fine. They reject the whole document with the offending key. CLI violations exit 2.
- **Unknown keys** are preserved in the document.

### 5. `model.slots` = 2 (implemented)

- **Memory:** `EngineConfig::n_slots` gets independent KV, indexer, GDP and MTP state per slot, plus per-slot rollback snapshots. Arena auto plans `slots × (ctx·5940 + 60 MiB)`.
- **Session state:** the session keeps each slot's cached ids, embeddings, rollback snapshot and splice record. The active slot's are swapped into `app::Engine`, which is what the Generator reads.
- **Routing** (`Session::route`):
  - The slot with the **longest reusable prefix** wins. That is path a (its cached ids are a proper prefix of the prompt) or path b (its last prompt is a prefix, rollback possible).
  - Ties go to the most recently used slot.
  - If no slot has a reusable prefix, the request goes to the **least recently used** slot.
- **Splice:** it tries every slot's record (most recent first), so a side request (title, summary) leaves the main conversation's cache **and** its reasoning-splice record intact.
- **Status:**
  - `model.slots` = N.
  - `cache.slots[]` = `{slot, tokens, requests, last_used_at}`, where `last_used_at` is unix seconds or null.
  - The request diag event already carries `slot`, and `cache.slot0_tokens` is unchanged.
- **Unload** resets to 1 slot; the next load uses `model.slots` again (reload tier).

### 6. HTTP fuzz

- **Unit** (`test_serve fuzz`, in both the opt and san builds): 6000 deterministic cases.
  - Inputs: random bytes and mutated seeds into `RequestParser::feed` (random slicing, pipelining, `reset`), and mutated JSON into `json::parse` / `parse_python` / `dump` round-trip / `sanitize_utf8` / `py_arguments` / `parse_chat_request` / `parse_messages_request` (also `count_tokens`).
  - Also checks that depth bombs are rejected.
- **Black-box** (`tests/fuzz_serve.py`): 4 workers against `nemo_san serve` on the synthetic CPU model, `--idle-min 0.05` so unload and autoload are part of the traffic, 20 s, seed 1. The traffic mixes:
  - random bytes
  - mutated requests
  - chunked abuse (extensions, trailers, bad sizes)
  - pipelining
  - partial sends and early closes
  - streams dropped mid-flight
  - random JSON on every API route
  - random admin calls: PUT config docs, load / unload (force) / cancel / reset-cache / events / logs, with and without the token
- **Black-box asserts:**
  - the process never dies, and `/health` answers every 40 cases per worker and at the end
  - no 500 except P1's `generation cancelled`
  - a valid request still gets 200 at the end
  - SIGTERM → 0
  - no ASan/UBSan line on stderr
- **Leaks:** LeakSanitizer does not exist on darwin/arm64. Instead, 6 s of the same traffic runs against a copy of `build/nemo` signed with `get-task-allow`, then macOS `leaks` must report 0 leaks.
- **Wiring:** `tests/run_fuzz.sh [san|leaks|all]`, and `tests/run_serve.sh all` runs it. Knobs: `NEMO_FUZZ_SECONDS` (0 skips), `NEMO_FUZZ_LEAK_SECONDS`, `NEMO_FUZZ_SEED`.

## 4. How to use

```bash
nemo serve --weights-dir W --idle-min 30                    # unload after 30 idle minutes; a request reloads
nemo serve --weights-dir W --load-on-start lazy             # listen at once, load on the first request
nemo serve --weights-dir W --autoload off                   # unloaded -> 503 + retry-after 5
nemo serve --weights-dir W --slots 2 --ctx 262144           # side requests do not evict the main conversation
nemo serve --weights-dir W --respect-dev-lock off           # ignore ~/nemo-engine/.realrun.lockdir
curl -s localhost:6366/admin/status -H "x-nemo-admin: $T" | jq '{state, reason, idle, dev_lock, cache: .cache.slots}'
cat ~/Library/Application\ Support/NemoEngine/server.lock   # {"pid":…,"port":…,"admin_token":…}
```

## 5. Test evidence

| Suite | Result |
|---|---|
| `bash tests/run_serve.sh all` | **opt:** unit 25 tests / 1255 checks, 0 failed; integration 24 tests / 365 checks, 0 failed (29.6 s).<br>**san:** same counts, 0 failed (45.4 s).<br>**fuzz:** unit fuzz ok; black-box `nemo_san` 801 cases / 20 s, ok (the one 500 was an admin-cancelled request); `leaks`: "0 leaks for 0 total leaked bytes". |
| P1/P2 baseline | Unit 20 / 1007 and integration 17 / 249 are all still in and green. |
| Metal synthetic smoke (`diag_synth metal`, `--slots 2`, manual) | Follow-up after a side request: path **a** in slot 0 (43 cached tokens). `kv_reserved` 21.6 MB vs 10.9 MB with 1 slot. Unload → load works. With 1 slot the same sequence is path **c**. Both servers exit 0. |
| `tools/idle_cycles.sh --dry-run` / without weights | Prints the plan + exact command (exit 0). Without weights: refuses, exit 2. Nothing under the weights dir is opened (existence checks only). |
| `tools/idle_cycles.sh` end to end on the **synthetic** CPU model | 20/20 PASS in 11 s: 3 cycles + idle + `--devlock`. Uses `--no-lock --devlock` and private `--lock-file` / `--dev-lock-dir`, so the real lockdir and server.lock were not touched. The cycle table shows the unload snapshot `saved`, warm restore 64 entries, hash = H0; idle unload after 3 s (`snapshot: saved`); stream `: loading` → answer; dev-lock refusal in 38 ms with the owner named. |
| Full suite set (§9 of the task) | See §5.1. |

New unit tests (`tests/test_serve.cpp`):
- **`config_p4`**
  - the GUI's default document parses with no errors and keeps the engine defaults
  - every advanced key maps onto `Opts` and round-trips (JSON-equal); shortest floats
  - `""` path semantics against `--kernels-dir` / `--tekken`
  - tiers (reload / restart / live, unchanged values not reported, live vs next)
  - 21 per-key validation errors and the 3 cross rules
  - flags (`--idle-min` fractions / bounds, `--slots`, `--respect-dev-lock`); lock paths flag > env > default
  - config file vs flags for the cross rule; arena auto per slot
- **`locks`**
  - server.lock: 0600 file, 0700 dir, JSON key order
  - in-process `flock` contention returns the holder JSON
  - atomic rewrite (new inode, no tail, lock moved, no temp left); release removes the file
  - stale takeover with the mode reset; release only if ours (renamed-over path survives); error under a regular file
  - DevLock: owner-line format, `owner_pid`, held by a live pid, stale takeover from a dead forked pid
  - release-only-if-ours, `signal_cleanup` (idempotent), an empty owner file counts as held
- **`core_idle`** (a `Core` on the synthetic model, 0.3 s idle)
  - status fields; status reads do not move `unload_at`
  - expiry → `unloaded`/`idle`, dev lock released, tokenizer kept, `idle_unload` event
  - autoload (`submit` → load → answer, `model_load` trigger request waiting 1)
  - a mid-period request pushes the unload to ≥ one full period after it
  - autoload off → `kNotLoaded` / 503; minutes 0 → timer off, then a live PUT turns it on
  - lazy start; dev lock held → `error`/`dev_lock` in < 2 s with the owner; backoff 503
  - admin load after the lock frees; unload releases; `respect_dev_lock` off; shutdown releases
- **`slots`**
  - routing: LRU on empty, side request to the other slot
  - paths a and b across slot switches, including in the slot that is not active
  - each slot's greedy output equals a one-slot engine running only that conversation (bitwise ids)
  - the one-slot engine loses path a to the side request
  - `slot_info`; LRU eviction; `reset_all`; `reset_slots(1)`
- **`fuzz`**: see §3.6.

New integration tests (`tests/test_serve.py`):
- **`t_idle`** (ctx 8192, 1.2 s idle, 1 s load delay)
  - status idle/dev_lock fields
  - non-generation traffic leaves `unload_at` alone; expiry → `idle`, dev lock released, `idle_unload` event
  - health/models/admin/count_tokens never load
  - OpenAI stream autoload: 200 + `: loading` before the model is up (< 0.9 s), state `loading` with queue depth 1; ≥ 3 keep-alives, all before the first token; `[DONE]`; `model_load` trigger request
  - non-streaming `/v1/messages` waits ≥ 0.9 s and answers
  - Anthropic stream: `message_start` + ≥ 3 `ping` before the first block
  - a 1500-token generation plus a queued request (~3–6 s busy, longer than the idle period): no unload under them; the unload comes ≥ one period after the last
  - live PUT `idle.minutes 0` → timer off, never unloads
- **`t_autoload_off`**: 503 + `retry-after: 5` on both APIs (a stream gets a plain 503); no load started; live PUT `idle.autoload true` → the next request loads.
- **`t_lazy_autoload`**: `startup` reason, timer off, no dev lock before the load; `count_tokens` does not load; the first request loads (`model_load` trigger request).
- **`t_server_lock`**
  - nested parent dirs; 0600; key order and values (`admin_token` = env, `version` = `VERSION`)
  - second instance → exit 4 with "another nemo serve is running (pid N, port P"; the holder's file untouched
  - clean exit removes the file; `admin_token` `""` without the env
  - SIGKILL leaves both locks; the next instance takes both over; `--lock-file` beats the env
- **`t_dev_lock`**
  - held lock → `error`/`dev_lock` in < 3 s; exact `status.dev_lock`; foreign lock untouched
  - 503 with the reason; `refused` event
  - load after release (owner line format `HH:MM:SS pid=N nemo serve (port P)`); unload releases, load re-takes, event sequence
  - `--respect-dev-lock off` loads beside the held lock; PUT `respect_dev_lock true` is reload tier and is then respected; someone else's lock is never removed
  - autoload failure: a waiting stream gets `: loading` then an error frame "model load failed: dev lock held …"; within the backoff a request gets 503 at once; a waiting non-streaming `/v1/messages` gets 503
- **`t_config_advanced`**
  - GET shows the advanced keys; PUT 8 advanced keys + `respect_dev_lock` → exactly those in `needs_reload` + `config_pending`; not applied before the reload
  - after unload + load: applied and round-tripped; shortest floats; the snapshot goes to the old file before the reload and to the new `arena_warm_file` after
  - `""` → back to the startup flag; `tekken` → restart tier; validation errors name the keys
  - `slots 2` at ctx 524288 → 400 `model.slots`; `slots 2` at ctx 256 → reload → 2 slots in status
- **`t_slots`**
  - `--slots 2`: 2 slots in status; after a side request the follow-up runs on **path a** with cached tokens > 0; `cache.slots` requests [2, 1]
  - 1 slot without the side request: path a and the **same greedy text**; 1 slot with it: path c/b
  - `--slots 2 --ctx 300000` → exit 2

### 5.1 Full suite set

Run on this branch, synthetic models only. The `config.cpp` literal / `last_used_at` / `dev_lock.path` edits came
after the first full pass, so `run_serve.sh all` and the GUI check were re-run on the final tree; the other suites do
not link `src/server/*` and were not affected.

| Command | Result |
|---|---|
| `bash tests/run_serve.sh all` | exit 0 (3 min 37 s). opt: unit 25 / 1255, integration 24 / 365 (28.8 s). san: 25 / 1255, 24 / 365 (50.9 s). fuzz: unit 6000 cases ok; black-box `nemo_san` 849 cases / 20 s, ok (2 admin-cancelled 500s); leaks: "0 leaks for 0 total leaked bytes" (223 cases). Re-run after the `dev_lock.path` rename: opt 25 / 1255, 24 / 365; san 25 / 1255, 24 / 365 (45.1 s); 0 failed. |
| `bash tests/run_metal.sh all` | exit 0: 25/25 tests, 261 checks |
| `bash tests/run_orchestrator.sh` | exit 0: 21/21 tests, 324 checks |
| `bash tests/run_diag.sh all` | exit 0: 13/13 (647 checks) and 8/8 (282 checks) |
| `make test-router` | exit 0: 29/29 tests, 553 checks |
| `make -f tests/kvsam.mk test-kvsam` | exit 0: 19/19 tests, 18 628 checks |
| `bash tests/run_eval.sh all` | exit 0: 10/10 (2076), 13/13 (363), 10/10 (322) |
| `bash tests/run_longctx.sh all` | exit 0: 7/7 tests, 34 checks, max RSS 185 MB |
| `make -f tests/diag.mk nemo` / `nemo-san` | exit 0 |
| `bash scripts/build_gui.sh --check` | exit 0: XCTest 64 tests (1 skipped: the opt-in Keychain test), 0 failures; headless smoke 6 cases, 79 checks, 0 failed |

## 6. Decisions (where the design or the contract left a choice)

1. **Sub-minute idle:** fractional `--idle-min` (≥ 0.016) as a flag only, no env var. The config value stays an integer for the GUI. `status.idle.minutes` reports ceil(minutes) as an int, and `idle.seconds` carries the exact period.
2. **"Save the snapshot (respecting `--arena-warm-interval`)":** the unload writes the snapshot **unless** the interval save after the last request already holds this arena. In that case the idle event says `snapshot: "current"` and nothing is written. "Dirty" means a request ran since the last successful save. A load resets it, so an unload right after a load writes nothing.
3. **`error` + autoload:** at most one autoload retry per 5 s after a failed load, so a held dev lock does not turn every request into a load attempt. The 503 says when the next retry is possible. `POST /admin/load` always retries.
4. **A dev-lock refusal is state `error`, reason `dev_lock`** (other load failures: `load_failed`). The design's state list has no separate "blocked" state, so the GUI can branch on the reason.
5. **Dead-pid stale takeover for the dev lockdir** (not in `realrun_lock.sh`). Otherwise a SIGKILLed server or bench would block every future load until someone removes the lockdir by hand. Our own pid never counts as stale.
6. **`model.advanced.tekken` is restart tier.** The tokenizer and template are loaded once at startup and kept across unloads; everything else under `model.*` is reload tier.
7. **Path knobs `""` = startup value** (not "engine default") for `kernels_dir`, `tekken` and `arena_warm_file`. The GUI writes `""` by default, and the app passes `--kernels-dir` for the bundle.
8. **`server.lock` atomic writes use rename + lock migration** rather than in-place rewrites. The contract asks for atomic writes, and an in-place `pwrite` could expose a torn file to the GUI.
9. **Admission:** with an empty queue and nothing active, a request is admitted even at `--queue 0`, so the request that triggers an autoload is never refused as "full".
10. **Test aid `NEMO_TEST_LOAD_DELAY_MS`** (env, tests only): sleeps before each load so the keep-alives of a request waiting for its autoload are observable on the millisecond synthetic load.
11. **The admin-cancel status was left alone.** A non-streaming request cancelled by `POST /admin/cancel` keeps P1's `500 generation cancelled`. The fuzzer accepts exactly that 500. A 503/499-style answer might be nicer; that is a P1 contract question.

## 7. Parent real-weight checklist (run by the parent; nothing here was run on real weights)

Before starting, quit the NemoEngine app: its `nemo serve` holds `server.lock`, and the tool would exit 4. Then build: `make -f tests/diag.mk nemo`.

1. **Dry run.** `tools/idle_cycles.sh --dry-run` prints the plan and the server command.
2. **10 cycles + idle.** `tools/idle_cycles.sh` (~10–20 min; the whole run goes through `tools/realrun_lock.sh`). Expect:
   - every cycle: footprint **< 500 MB while unloaded**, `/health` ready, greedy hash **= H0** after each reload, the unload snapshot `saved`, warm entries restored > 0
   - `load_ms` per cycle printed (§3 expects ~0.85–3.5 s warm)
   - idle unload (`idle.minutes 1` via PUT) → `idle_unload` event → a streaming request gets `: loading` keep-alives → reload → answer → hash = H0
   - SIGTERM → 0, `server.lock` gone
   - The table goes to `build/idle_cycles/summary.txt`. If the unloaded footprint does not hold, record the numbers: that is the trigger for the `execv` fallback (§3).
3. **Dev lock with a bench.** `tools/idle_cycles.sh --devlock --cycles 2`. Not wrapped; the server holds `~/nemo-engine/.realrun.lockdir` while loaded. Expect:
   - while loaded, `REALRUN_WAIT=6 tools/realrun_lock.sh true` exits 75
   - after unload, the contender `tools/realrun_lock.sh sh -c "sleep 20"` holds the lockdir, and `POST /admin/load` fails fast with `dev_lock` naming it
   - after the contender finishes, the load succeeds and the hash = H0
   - For a real bench, pass `--bench-cmd "<bench command without its own realrun_lock.sh>"`: the tool already runs the contender under `realrun_lock.sh`.
4. **Slots.** `tools/idle_cycles.sh --cycles 3 -- --slots 2 --ctx 262144`, then by hand, with the server running:
   - main turn → side request → follow-up
   - check `/admin/logs` that the follow-up's `request` event has `path: "a"` and `slot` = the main slot
   - note `memory.kv_reserved` and the arena (`slots × planned`)
5. **Optional.** `tools/idle_cycles.sh -- --ctx 1048576` (the default) and `-- --spec auto`: unload/reload with the MTP state and the 1M KV mmaps.

## 8. Gaps / risks

- **Real-weight acceptance is pending** (§7): the < 500 MB unloaded footprint, the reload time and hash stability on Metal with 24 GiB arenas. The `execv` fallback is not built.
- **GUI side (merged, §10):**
  - The GUI's error heuristic treats a message containing "weights" as *weights missing*. A dev-lock refusal can contain "weights" (e.g. an owner line `bench --weights-dir …`), so check `status.reason == "dev_lock"` (or the `dev lock held` prefix) first. Not changed here.
  - `server.lock` carries the admin token (mode 0600, user-only directory): treat the file as a secret.
  - `EngineArgs.environment` passes the app's environment to the server. If `NEMO_LOCK_FILE` were set there, the server would lock that path while the app's orphan scan looks at the default one. launchd does not set it; harmless in practice.
- **`tools/realrun_lock.sh` has no stale detection.** A SIGKILLed holder leaves the lockdir, and every later dev run waits `REALRUN_WAIT` (1500 s) and then exits 75. `nemo serve` takes over dead-pid lockdirs; recommend the same check (`kill -0` on the owner's pid) in `realrun_lock.sh`. Not changed here: it is shared tooling.
- **Lock window.** The server holds the dev lock only while loaded (§10.5). A bench started while the server is unloaded makes the next autoload fail for the bench's duration, with a 503 naming the owner and one retry per 5 s.
- **2 slots double the KV reservation.** That is why 2 slots are capped at ctx 262144; auto arena accounts for it. Only synthetic CPU/Metal runs so far.
- **The fuzz is time-budgeted** (20 s + 6 s). Cases are deterministic per worker seed; thread interleaving is not. `leaks` sees only reachable/unreachable heap at one instant, after the traffic quiesces.
- **Unit-test output** includes the Core's stdout lifecycle lines (`{"ev":"state",…}`) from `core_idle`: harmless noise.

## 9. Parent wiring (root `Makefile`, at merge)

```make
test-serve: ; tests/run_serve.sh            # now opt + san + fuzz (~2.5 min more for the fuzz + leak check)
test-fuzz:  ; tests/run_fuzz.sh
```

## 10. Merge with main (P4 GUI side) and integration

`p4-gui` (`889085b`, merged to main as `9dda13b`) edited the same GUI files as this branch's minimal sync. The merge
`0d95a58` takes `p4-gui`'s versions: capability-aware tiers (`ServerCapabilities.p4` from `idle.timer` /
`dev_lock`), and `legacyFlagOnlyConfigKeys` / `legacyStoredOnlyConfigKeys` used only for P1–P3 servers. On top of
those it changes only what a real P4 server needed:

| Item | Resolution |
|---|---|
| `testAcceptedFlagsMatchTheServerSources` failed: 4 new serve flags | `EngineArgs.serveFlags` + `--slots`, `--respect-dev-lock`, `--dev-lock-dir`, `--lock-file` |
| `testFlagOnlyKeysMatchTheServer` would see 18 of 20 keys | the regex keeps `[a-z0-9_]` (from this branch), so `mtp2_thresh` / `mtp2_q2_thresh` count and the test takes its "all 20 read → all reload" branch |
| Smoke "P4: every advanced knob is reload tier" required `engineRestartKeys` to be empty | the GUI's full document has `network.port` 6366 vs the spawn's `--port 0`, which is restart tier by design (verified by a PUT against a running server). The check now requires no `model.*` key in the restart tier |
| Smoke lazy case: chat while unloaded expected 503, got 200 | P4 autoload is on by default: the spawn pins `--autoload off` (the autoload path is covered by `t_lazy_autoload`) |
| `tests/gui_smoke.sh` | `p4-gui`'s per-case `HOME` keeps every server's `server.lock` and dev lock in the scratch tree. This branch's `NEMO_LOCK_FILE` / `NEMO_DEV_LOCK_DIR` exports are dropped: the P4 lifecycle check asserts the lock under that `$HOME` |
| `dev_lock` shape (GUI reconcile item 5) | the server's status field was renamed `dir` → `path` before the merge (`{respect, held, owner, path}`) |
| `server.lock` (items 3, 4) | the default path follows `$HOME`. Atomic rewrites flock the temp file **before** the rename, so the path's inode is flock-held at every instant. The smoke's own-lock check (pid, port, token, 0600, flock-held, adoptable) passes |
| `""` path knobs and PUT precedence (items 1, 2) | as §3.4: `""` = startup value, a PUT overrides the flags for the next load. The smoke's empty-path PUT → unload → load → chat passes |
| 2-slot auto arena (open question in `REPORT-p4-gui.md` §4) | the server subtracts one window per slot. Follow-up commit: `MemoryEstimator.autoArenaMB(ctx:slots:)` does the same (64 GB reference: 2 slots → 22 GiB at 256K, 13 GiB at 1M), with a drift check on `config.cpp`'s per-slot formula |

Evidence on the merged tree (synthetic models only):

| Command | Result |
|---|---|
| `bash scripts/build_gui.sh --check` (merge, then again after the follow-up) | exit 0: XCTest 86 tests (1 skipped), 0 failures; smoke prints `server capabilities: p4=true (idle.timer active, dev_lock present)`; **7 cases, 110 checks, 0 failed**; `build_gui --check: OK` |
| server code | unchanged by the merge (main's side touched no `src/`), so §5.1 stands for the server and engine suites |


## 11. Parent real-weight acceptance (2026-12-19, Metal, this Mac, `tools/idle_cycles.sh`)

Run after merging P4 on main (`edd3e64`: serve/GUI default `advanced.dense_skip = "router,idx_k"` per REPORT-longctx §8; chat CLI default unchanged).

1. **`tools/idle_cycles.sh --weights-dir weights` (default ctx 1M, 1 slot): 12/12 PASS.**
   - 10 × `/admin/unload` → `/admin/load`: every cycle `saved`, `/health` ready, greedy hash == H0; unload wall 311–622 ms; footprint while unloaded **178 MB** (limit 500 MB); load 4.0–4.8 s warm; footprint loaded 19.9 GB (arena touched); warm entries restored 4807.
   - idle: `PUT idle.minutes 1` → unload after 60 s, reason `idle`, `idle_unload` diag event, footprint 178 MB, `idle.unload_at` null while unloaded; streaming request gets `: loading` after 23 ms (3 keep-alives), first token after 5.53 s; `model_load trigger=request`, greedy hash == H0.
   - SIGTERM → exit 0; `server.lock` removed.
   - **`--devlock --cycles 2`: 21/21 PASS.** server holds `.realrun.lockdir` while loaded, a real run waits (`realrun_lock.sh` exit 75), unload releases it; competing bench holds it → `POST /admin/load` fails fast (43 ms, reason `dev_lock`, owner named), requests 503 meanwhile; after the bench load succeeds, hash == H0; SIGTERM releases lockdir + lock file.
   - **`--slots 2 --ctx 262144 --cycles 3`: 12/12 PASS.** load 4.9 s, footprint 20.9 GB loaded, warm 5155, unload footprint 90–171 MB, load 4.2–4.9 s, hash == H0; idle-unload/reload works with 2 slots. (Multi-slot routing/splice semantics covered by synthetic tests.)
2. Not run here: the `execv` fallback (not built). The default 1M-ctx run above did exercise 1M KV reservation with 1 slot.
