# REPORT — perf2-reload-drain: graceful admin drain for `/admin/reload` and `/admin/unload`

Branch `perf2-reload-drain` (base `9de2161`). Synthetic tests only: no real weights loaded, no live server run,
port 6366 never touched.

**Hard gates (followed throughout):** never load real weights in tests or benches. Never run `nemo` /
`nemo serve|bench|chat|eval|vision`, `build/NemoEngine.app`, or anything that reads `~/nemo-engine/weights`,
`~/Library/Application Support/NemoEngine`, `~/.cache/nemo-engine`, `~/Library/Logs/NemoEngine` or
`.realrun.lockdir`. Never touch port 6366. Only this worktree and `~/.hermes/cache/scratch/nemo-perf2/impl/reload-drain/`
were written. The only things run were the synthetic suites (`tests/run_serve.sh opt|san`, tiny generated models
on `--backend cpu`) and a TSan build of the unit tests.

## TL;DR

- **Part of the brief's premise is wrong.** There was no `/admin/reload` endpoint. A plain `POST /admin/unload` on a
  busy engine **already refused with 409**; it never cancelled anything. Only `{"force":true}` cancelled. The
  05:59:11 timeline in `server/REPORT.md` also shows that req33's cancel did **not** come from the server's admin
  unload path (details below). So nothing in the server could have cancelled req33 by accident. The real gap was
  different: a busy engine had no way to defer an unload or reload. Callers could get a 409 (the GUI's "Reload to
  apply" failed with a toast, and memory-pressure unloads were skipped) or force it and lose the work.
- **Implemented:** `POST /admin/unload` and the new `POST /admin/reload` are graceful by default. On a busy engine
  they answer at once with **202 `{"status":"draining",…}`**, cancel nothing, and run on the engine thread once the
  requests in flight at that moment have finished. Requests that arrive while draining queue *behind* the action:
  - pending reload: they run on the reloaded model;
  - pending unload with autoload on: the model loads again for them;
  - pending unload with autoload off: 503 `model_not_loaded` plus `retry-after`.
- **Force path:** `?force=1`, `?force=true` or the body `{"force":true}` keeps today's immediate cancel. Forced
  unload keeps `cancel_reason` `unload`; forced reload adds `reload`, with the message `model reloading:
  generation cancelled`.
- **Idle engine:** both act at once, as before; the old answer shape gains extra fields.
- **Other rules:**
  - Only one action can be pending, and the last request wins.
  - `POST /admin/load` during a pending unload turns it into a reload, so the GUI's unload-then-load still works.
  - The idle timer is suspended while an action is pending.
  - Shutdown drops a pending drain and never waits for it.
- **Visibility:**
  - `/admin/status` gains `drain` and `totals.drains`.
  - New log events: `admin_drain` (phases `pending|repeat|replaced|complete|forced|dropped`) and `admin_action`.
  - `/admin/events` gains a `drain` event.
- **Tests, all green:**

  | Suite | Result |
  |---|---|
  | `tests/run_serve.sh opt` | test_serve 41 tests / 1907 checks / 0 failed; test_serve.py 27 tests / 505 checks / 0 failed |
  | `tests/run_serve.sh san` (ASan + UBSan) | the same counts, 0 failed |
  | TSan build, `core_drain core_idle core_cancel` | 3 tests / 250 checks / 0 failed, **no ThreadSanitizer warnings** |
  | `make -f tests/diag.mk nemo -j6` | compiles clean under `-Werror` |

- No CLI flag or `model.advanced.*` key changed, so the GUI contract is untouched. The GUI needs no change and
  `swift test` was not needed (see GUI below).

## The premise, checked against the live log

`~/.hermes/cache/scratch/nemo-perf/server/run.log`:

| time | event |
|---|---|
| 05:57:18 → 05:59:11.480 | req33 (stream, 37K prompt) `cancelled_prefill cached=22976`, `total_ms` 112 536 |
| ~05:59:11.246 | req34 (347-token non-stream side call) **arrives**: `queue_ms` 234.6, so it was already queued *before* req33's cancel |
| 05:59:11.48 → 05:59:15.41 | req34 runs and completes (path `c`); interval snapshot save at 15.41 |
| 05:59:17.63–17.95 | `unload` (320 ms) — 2.2 s after req34 ended, on an **idle** engine |
| 05:59:18 → 05:59:23.64 | `model_load` trigger `admin`, spec `auto` |

- **Not a forced unload.** The engine thread checks `want_unload_` *before* the queue, and a forced unload also
  cancels every queued job. A forced unload would have unloaded before req34 and cancelled it too.
- **Not a plain unload either.** A non-force unload while busy was a 409. The unload came after the engine went
  idle. This fits the GUI's "Reload to apply" (`unload(force:false)` then `load()`, `AppModel.swift:390`) clicked
  after the spec off→auto change, or retried once the 409 cleared.
- **Most likely cause of req33's cancel:** a client-side abort. The agent client queued a title/summary side call
  and then dropped the long stream. `POST /admin/cancel` is the other possibility. Before perf-cancel-metrics the
  log could not tell these apart. Now it can (`cancel_reason` `client` or `admin`), so the next occurrence will
  settle it.

So graceful drain does **not** by itself prevent a repeat of req33. What it does:

- makes an admin reload or unload on a busy engine safe and deterministic (no 409 dead end, no lost work);
- makes `force` an explicit choice;
- removes the GUI's "Reload failed: HTTP 409" path.

## What changed (file:line)

**`src/server/core.hpp`**

- `:123` `struct AdminAnswer` with `admin_load()` / `admin_unload(force)` / `admin_reload(force)`. They never
  block; the answer is the HTTP status plus a JSON body.
- `request_load` / `request_unload` / `request_reload` wrappers keep the old status/message API.
- Private helpers: `live_locked`, `drain_locked`, `drop_pending_locked`, `cancel_all_locked`.
- `:202` pending state:
  - `pend_` (`kPendNone|kPendUnload|kPendReload`), `pend_since_`;
  - `drain_ahead_`: the barrier, i.e. the queued jobs admitted before the first drain request, which sit at the
    front of the FIFO;
  - `pend_active_`, `pend_ran_`, `pend_requests_`;
  - `reloading_`: a reload's unload is in progress, and admissions wait for its load;
  - `unload_reason_`, `totals_drains_`.
- `:223` `test_decode_delay_ms_`.

**`src/server/core.cpp`**

- `:120` env `NEMO_TEST_DECODE_DELAY_MS` (tests only, like `NEMO_TEST_PREFILL_DELAY_MS`). It sleeps after each
  decode forward so an action can land mid-generation. When unset, production pays only a 0-compare branch in the
  per-forward hook.
- `:196` `idle_deadline_locked`: no idle deadline while `pend_` or `reloading_`.
- `:271` `submit`:
  - admission uses `live_locked()`;
  - a job admitted during a pending unload does not set `want_load_`; `do_unload`'s existing tail reloads for it;
  - `:294` `not_loaded_error` gives a specific message during a pending unload.
- `:321` `withdraw`: a client-gone queued job ahead of the barrier decrements `drain_ahead_`.
- `:344` `live_locked`, then:
  - `:371` `drain_locked`: barrier, last-wins, 202 `draining` body, diag and bus data;
  - `:434` `admin_load`: a pending unload becomes a reload;
  - `:460` `admin_unload`;
  - `:504` `admin_reload`: when nothing is loaded, a reload is a load; otherwise unload with reason `reload`,
    then load with `next_`.
- `do_load`: clears `reloading_` and enters `loading` under one lock, so there is no admission gap.
- `fail_queued` resets the barrier.
- `:937` engine loop: when `pend_` is set and `drain_ahead_ == 0`, which is only checked while nothing is active,
  the pending action becomes `want_unload_` (+ `want_load_` for a reload) under the admission lock. The existing
  unload and load paths then run, so `prefix_persist` save, snapshot and dev-lock release are unchanged.
  - Popping a job decrements the barrier.
  - Each job end while pending increments `pend_ran_`.
  - `:994` emits `admin_drain complete`. With autoload off, requests admitted behind a reload that an unload then
    replaced fail with 503 instead of silently reloading.
  - `:1125` shutdown drops the pending drain (`phase:"dropped"`).
- `kUnload` uses the recorded reason (`manual` | `reload`).
- `:1275` `/admin/status` `drain` object; `totals.drains`.

**`src/server/serve.cpp:811`**

- `/admin/unload` and the new `/admin/reload` parse `force` from the query (`1|true|0|false`, anything else is
  400 `invalid_parameter`) and from the JSON body (`{"force":true}`, as before); either form is enough.
- `/admin/load` returns the `AdminAnswer` body (same shape as before).

**`src/server/session.{hpp,cpp}`**

- `Job::kReload = 6`, `cancel_name` `"reload"`, 503 message `model reloading: generation cancelled` (code
  `cancelled`).

**Docs**

- `docs/serve-api.md`:
  - §7: error table and `cancel_reason` list;
  - §9: admin table (load/unload/reload);
  - new **§9 "Graceful drain"** (`:365`) with exact responses, admission rules, last-wins, force, cancel,
    idle-timer and shutdown behavior, log and bus events;
  - status example, `reason: reload`, `totals.drains`, `drain` field, events table.
- `docs/client-wiring.md` and `docs/design-gui-app.md` admin snippets.

**Tests**

- `tests/test_serve.cpp:5150` `test_core_drain` (`core_drain`, 7 scenarios, 127 checks):
  - reload during prefill;
  - unload during generation with prefix persist;
  - autoload off with 503, load→reload, last-wins, and a replaced reload failing its waiters;
  - force reload and force over a pending drain;
  - idle immediate paths;
  - barrier with queued jobs and a withdraw;
  - shutdown dropping the drain.
- `tests/test_serve.py:1702` `t_drain` (HTTP):
  - reload mid-prefill, with a side request waiting behind it;
  - unload mid-generation plus autoload;
  - `?force=1` and body force;
  - bad force → 400;
  - idle reload/unload; `GET /admin/reload` → 405;
  - `/admin/shutdown` with a pending drain;
  - `/admin/events` `drain` frames;
  - autoload-off 503 on both APIs.
- `t_lifecycle` (`:922`): "unload while busy → 409" is now "→ 202 draining (ahead 2)". The test then sees the
  drained unload run after the queued request and reloads before its later steps.

### Exact responses (HTTP 202 unless noted)

| call | engine | body |
|---|---|---|
| unload | idle, loaded | `{"status":"unloading","message":"unloading","action":"unload","draining":false,"forced":false}` |
| unload | not loaded | 200 `{"status":"ok","message":"not loaded"}` (unchanged) |
| unload / reload | busy | `{"status":"draining","message":"… pending: waiting for N request(s) in flight …","action","draining":true,"forced":false,"waiting":{"active","ahead","queued_behind"},"replaced":null\|"unload"\|"reload"}` |
| unload `force` | any | `{"status":"unloading",…,"forced":true,"cancelled":"req_…"\|null,"cancelled_queued":N}` |
| reload | idle, loaded | `{"status":"reloading","message":"reloading","action":"reload","draining":false,"forced":false}` |
| reload | not loaded / error | `{"status":"loading","message":"not loaded: loading","action":"reload",…}` |
| reload `force` | any | `{"status":"reloading",…,"forced":true,"cancelled",…}` |
| load | unload pending | `{"status":"draining","action":"reload","replaced":"unload",…}` |
| any | stopping | 409 `{"status":"error","message":"server is stopping"}` |

**Precedence.** Force always wins: it drops a pending drain and acts at once. Among non-force requests the last
one sets the action, and the barrier of the first one stays. An action already executing (an immediate reload
mid-unload) is not undone; a later non-force request drains behind the requests queued meanwhile.

## GUI

- `AdminClient.unload` accepts 200 and 202 and does not decode the body (`AdminClient.swift:421,457`).
- Status decoding ignores the new keys.
- `AppModel.reloadToApply` (`unload(force:false)`, wait up to 10 s for `unloaded`, then `load()`) now works on a
  busy engine. If the drain finishes within 10 s, the unload then load go through as before. If not, `load()`
  turns the pending unload into a reload, so the reload still happens without a cancel. Before this change it
  ended in "Reload failed: HTTP 409".
- The memory-pressure unload (`AppModel.swift:889`) now drains instead of 409-skipping. The GUI's policy only
  unloads an idle model anyway.

**No GUI change needed. No flag or config key changed, so the contract tests are unaffected and `swift test`
was not run.** An optional follow-up is to have `reloadToApply` call `POST /admin/reload` directly when it
exists, with a fallback on 404 for older servers. Not done, to keep this change server-only.

## Tests run (exact)

| command | result |
|---|---|
| `make -f tests/diag.mk nemo -j6` | builds clean (`-Werror`) |
| `tests/run_serve.sh opt` | `test_serve: 41 tests, 1907 checks, 0 failed`; `test_serve.py (opt): 27 tests, 505 checks, 0 failed, 46.9 s` |
| `tests/run_serve.sh san` | `test_serve: 41 tests, 1907 checks, 0 failed`; `test_serve.py (san): 27 tests, 505 checks, 0 failed, 79.0 s` |
| TSan (`-fsanitize=thread`, built in the scratch dir from `tests/serve.mk` sources): `test_serve_tsan core_drain core_idle core_cancel` | `3 tests, 250 checks, 0 failed`, 0 ThreadSanitizer reports |
| `core_drain` alone (opt), 3 repeats + 1 final | 118 checks each before the replaced-reload sub-case was added; 127 checks, 0 failed on the final code |

- The only stderr warning in the runs (`file size 186696 != header total …`) is the pre-existing corrupt-file
  case of `prefix_session`.
- Logs: `~/.hermes/cache/scratch/nemo-perf2/impl/reload-drain/{opt2,san,tsan}.log`.

## Expected real-weight effect

- **Compute paths unchanged:** no change to prefill, decode, KV or prefix code. Greedy and bitwise identity are
  preserved; the unchanged suites (bitwise reuse, prefix, spec auto) pass.
- **Reload or unload on a busy engine:**

  | | before | after |
  |---|---|---|
  | plain request | 409 | waits for the work in flight; no cancel |
  | `force` | lost the prefill (req33-sized: 112.5 s) | unchanged (still cancels) |

  After a drain, the reload costs ~5.6 s as before. Later requests queue behind it with keep-alives.
- **Latency trade-off:** a drain waits as long as the active request plus everything queued ahead. That can be
  minutes for a 16K-token generation at ~70 tok/s. Use `/admin/cancel` or `force` to cut it short.

## Risks / open questions

1. **Behavior change:** non-force `POST /admin/unload` on a busy engine is 202 `draining` (was 409). A client
   that treated 409 as "not done, try later" now gets a deferred unload. No such client exists in the repo besides
   the GUI, which handles 202.
2. **No drain timeout.** A pending action waits for as long as the work takes. Options: a `drain_timeout_s` (then
   force or give up), or refusing a drain when more than N s of work is ahead. Not added because it would need a
   new config key and GUI contract work; the parent can decide.
3. **Requests during a pending unload with autoload on** load the model again right after the unload. This is
   consistent with any unload + autoload, but means an automation unload under steady traffic is followed by a
   reload. Memory-pressure callers that need it to stick should turn autoload off.
4. **`reason: reload`** is a new `unloaded` reason, shown briefly during a reload. The GUI treats unknown reasons
   generically (`ServerState.swift:248`).
5. **`cancel_reason: reload`** is a new value (forced reload only). Log tools that enumerate reasons should add it.

## Parent A/B steps (real weights; parent-run only, through the usual realrun lock)

Against the parent's own running server (`P`, `A` as in `docs/client-wiring.md`), with a long prompt in flight:

```bash
# A (graceful): start a long request (e.g. a 30K-token stream), then while it is in prefill:
curl -s -H "$A" -X POST $P/admin/reload            # expect 202 {"status":"draining","waiting":{"active":"req_…","ahead":1}}
curl -s -H "$A" $P/admin/status | jq .drain        # action reload, waiting_for = the request, idle.unload_at null
# expect: the stream completes normally (usage, prefill_ms, no cancel_reason), then
# admin_drain {"phase":"complete","waited_ms":≈remaining work,"ran":1}, unload, model_load trigger admin
curl -s -H "$A" "$P/admin/logs?tail=50" | jq '.lines[] | select(.ev=="admin_drain" or .ev=="request" or .ev=="model_load")'

# B (force = old behaviour): same long request, then
curl -s -H "$A" -X POST "$P/admin/reload?force=1"  # expect 202 {"status":"reloading","forced":true,"cancelled":"req_…"}
# expect: request event finish cancelled, cancel_reason "reload", cancel_phase prefill, prefill_ms = lost work
```

**Decision rule:** keep the graceful default if A shows zero cancelled prefill and a reload after
`waited_ms` ≈ remaining work, and B reproduces the immediate cancel. If drains are too long in practice, add the
drain-timeout knob (risk 2).
