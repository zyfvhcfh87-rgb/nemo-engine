# REPORT — perf-cancel-metrics (audit item 6b)

Branch `perf-cancel-metrics` (base `main` 09ed57e). This change fixes the zeroed metrics on requests cancelled
during prefill. It also keeps the partial prefill under `spec=auto` (`spec=off` already kept it) and records who
cancelled (`kAdmin` vs `kClient`). Sources: nemo-perf `server/REPORT.md` §2.4, §3.3 items 5–6, §6 lever 5, §8 E4;
`cc-crosscheck/REPORT.md` H4; `SYNTHESIS.md` item 10.

No real weights were loaded. Every test below runs on synthetic mini-models (`tests/orch_synth.hpp`,
`build/diag_synth cpu`). The parent's real-weight check is §6.

## 1. The bug (verified in code, as reported)

- `Session::run` returned from its `diag::Interrupted` catch before `res.path / prefill_ms / prefill_tok_s /
  usage.prompt / usage.cached` were set. A request cancelled during prefill was therefore logged as
  `prompt_tokens=0, cached_tokens=0, prefill_ms=0, ttft_ms=0, path="-"`, with no `phase` event.
- `Generator::start` added to `E.st.prefill_us / prefilled` only on completion. The summary therefore dropped all
  cancelled prefill work. In the live log that was 375.58 s (12.2 % of actual prefill).
- The `cancelled_prefill` prefix event carried only `cached`.
- Under `spec=auto` the catch called `E.reset_cache()`, which threw the partial KV away.
- `kAdmin` and `kClient` share the API message `"generation cancelled"`. Nothing in the log told them apart.

## 2. Changes (file:line on the branch)

| Area | Change | Where |
|---|---|---|
| Generator progress on interrupt | `start()` resets `last_*` up front and wraps the prefill in `try`. On `diag::Interrupted` it records `last_reuse_`, `last_prefill_us_` (wall time up to the interrupt), `last_forwarded_ = pos(slot) − reuse`, `last_interrupted_`, then rethrows. It also adds to new `Stats` counters `cancelled_prefills / cancelled_prefilled / cancelled_prefill_us`. `last_common_` = common prefix of the cached ids and the prompt, taken before the reuse decision | `src/app/engine_host.cpp:952-961, 1004, 1061-1075`; getters `src/app/engine_host.hpp:355-362` |
| Auto: cached ids never outlive the KV | The auto branch clears `E.cached / cached_emb / snap` before `AutoSession::start` (which resets the slot). When a prefix kept by a cancel is dropped, it logs `prefix {cached, common, action:"reset", spec:"auto"}` | `src/app/engine_host.cpp:962-974` |
| Auto: MTP rows aligned on interrupt | The stop hook throws at `forward_end`, after the forward completed (KV/GDP/hidden at `r.end`) but before that chunk's `mtp_append`. `AutoSession::start` now appends the chunk's MTP rows in a `catch (...)` (guarded by `pos == r.end && mtp_len == r.begin`) and rethrows. KV, GDP and MTP rows then all end at the same position. Without this, MTP rows lag the KV by one chunk; the test fails when the change is reverted | `src/core/model.cpp:2339-2353` |
| Session prefill-cancel path | Keeps the partial prefix for `spec` `off` **and** `auto` (was off only): `E.cached = prompt[0:pos]`. `mtp`/`lookup` still reset. It fills `res.path / prefill_ms / prefill_tok_s / prefilled / usage.cached`. The extended `cancelled_prefill` event carries `id, prompt_tokens, reused, common, tokens, us, tok_s, path, reason, spec[, mtp_rows]` | `src/server/session.cpp:328-361` |
| Early usage | `res.usage.prompt` is set when the job starts, so every exit reports it (queued cancel, prefill cancel, error) | `src/server/session.cpp:269` |
| Cancel reason / phase | `cancel_name()` maps `Job::Cancel` to `client`, `admin`, `shutdown`, `unload` or `overflow`. `JobResult.cancel_phase` is `queued`, `prefill` or `decode`. The API error text is **unchanged** | `src/server/session.cpp:26-36, 275-285, 287, 351, 467`; `session.hpp:41, 87-88, 97-98` |
| Completed requests | `res.prefilled = prompt − reuse`. No existing formula changes | `src/server/session.cpp:377` |
| Request event + bus | `request` event: `prefilled_tokens` (all requests); `cancel_reason`, `cancel_phase` (cancelled only). `request_end` bus event (cancelled only): `cancel_reason`, `cancel_phase`, `prefill_ms` | `src/server/core.cpp:636-655` |
| Status totals | `totals.cancelled`, `totals.cancelled_prefill_ms` | `src/server/core.cpp:660-663, 942-943`; `core.hpp:206-207` |
| Summary | Adds `cancelled_prefills`, `cancelled_prefilled_tokens` and `cancelled_prefill_ms`. `prefilled_tokens / prefill_ms / prefill_tok_s` stay completed-only, so `Σ phase.tokens == prefilled_tokens` still holds | `src/app/engine_host.cpp:466-469` |
| Test aid | `NEMO_TEST_PREFILL_DELAY_MS` (0–1000) makes the serve progress hook sleep after each prefill forward, so cancels land mid-prefill on the fast synthetic model. Same pattern as `NEMO_TEST_LOAD_DELAY_MS`; never set in production | `src/server/core.cpp:115-117, 202-208`; `core.hpp:186` |
| Docs | serve-api §7 (cancel telemetry, partial prefix, summary), status `totals`, `request_end`; design-gui-app §5.4 item 8; log schema comment | `docs/serve-api.md:309-324, 395, 419, 433`; `docs/design-gui-app.md:400-404`; `src/diag/log.hpp:41-48, 56-61, 78-81` |

### Schema additions (all additive)

- **`request` log event:** `prefilled_tokens` (always). When cancelled, also `cancel_reason` and `cancel_phase`.
  A cancelled prefill now reports real `prompt_tokens`, `cached_tokens`, `path`, `prefill_ms` and `prefill_tok_s`
  (`= prefilled_tokens / prefill_s`). `ttft_ms` stays 0 because no token was produced, so TTFT averages are not
  polluted. Queued cancels and pre-model errors (e.g. `context_length_exceeded`) now report `prompt_tokens` instead
  of 0.
- **`prefix` `cancelled_prefill`:** `cached` (as before: ids kept, = KV position) plus `id, prompt_tokens, reused,
  common, tokens, us, tok_s, path, reason, spec[, mtp_rows]`.
- **`prefix` reset under auto:** `{cached, common, action:"reset", spec:"auto"}`. Emitted only when a prefix kept by
  a cancel is dropped.
- **Summary:** `cancelled_prefills`, `cancelled_prefilled_tokens`, `cancelled_prefill_ms`. Actual prefill time is
  `prefill_ms + cancelled_prefill_ms`.
- **`/admin/status` `totals`:** `cancelled`, `cancelled_prefill_ms`. **`request_end`** (cancelled): `cancel_reason`,
  `cancel_phase`, `prefill_ms`.

## 3. Tests

| Suite | New / changed coverage | Result |
|---|---|---|
| `build/test_serve` (unit, -O2) | `prefill_cancel` extended. Client cancel on path c: fields, summary counters, unchanged completed totals, retry path a == cold. Admin cancel on path a: reuse + forwarded, event fields incl. `common/reason/path/tokens`, summary text, twice-resumed == cold, then an unrelated prompt. **New** `prefill_cancel_auto`: `spec=auto` cancel keeps ids == KV, `mtp_len == pos`, event `mtp_rows`, retry resets with `common` logged, greedy == cold auto engine; second cancel (admin) then an unrelated prompt == cold. **New** `core_cancel`: through `Core`, admin cancel + client cancel mid-prefill; request event fields, `cancelled_prefill` reason, status totals, summary, retry path a with `cached == kept` | see §3.1 |
| `tests/test_serve.py` | **New** `t_cancel_prefill`, real HTTP server on the synthetic model, for `--spec off` and `--spec auto`. Admin cancel (terminal frame text unchanged) and client disconnect mid-prefill. Request-event fields, `cancelled_prefill` event, partial KV kept (`cached == cached_tokens + prefilled_tokens`), auto `mtp_rows` aligned, status totals and cache tokens, retry (off: path a, `cached == kept`; auto: path s), output stable and == a fresh server, summary counters == Σ request events | see §3.1 |
| `tests/fuzz_serve.py` | Server runs with `NEMO_TEST_PREFILL_DELAY_MS=2` so drops and admin cancels land mid-prefill. New `check_request_log` invariants: every cancelled request names `cancel_reason`/`cancel_phase`; a cancelled prefill has prompt/path/prefill_ms/prefilled > 0 and generated 0; no `cancel_reason` on non-cancelled requests; completed: `prefilled == prompt − cached`; summary `cancelled_prefills/_tokens` == Σ request events | see §3.1 |
| Existing suites | All existing checks unchanged. No existing assertion needed editing | see §3.1 |

### 3.1 Results

`tests/run_serve.sh all` (synthetic only, 4 min 45 s, exit 0):

| Step | Result |
|---|---|
| `build/test_serve` (-O2) | 28 tests, 1,396 checks, 0 failed. New: `prefill_cancel` (extended), `prefill_cancel_auto`, `core_cancel` |
| `test_serve.py` (opt) | 25 tests, 434 checks, 0 failed (37.5 s). New `t_cancel_prefill` 9.8 s, 70 checks |
| `build/test_serve_san` (ASan + UBSan) | 28 tests, 1,396 checks, 0 failed |
| `test_serve.py` (san, `nemo_san`) | 25 tests, 434 checks, 0 failed (63.7 s) |
| Unit fuzz (`test_serve_san fuzz`) | ok |
| Black-box fuzz (`nemo_san`, 20 s, seed 1) | ok: 746 cases, **18 requests cancelled in prefill**, all invariants held, no sanitizer report |
| Leak check (6 s, seed 2) | ok, 0 leaks |

Also run, because `Generator::start`, the summary and `AutoSession::start` are shared with the CLI:

| Suite | Result |
|---|---|
| `tests/run_diag.sh opt` (nemo chat/bench JSONL schema, SIGINT-in-prefill, summary keys, Metal synthetic) | 13/13 tests, 647 checks, 0 failed |
| `tests/run_orchestrator.sh opt` (AutoSession / spec sessions bitwise) | 21/21 tests, 324 checks, 0 failed |

- `make -f tests/diag.mk nemo` compiles clean (built by the suites above).
- Skipped: the `san` halves of `run_diag.sh` and `run_orchestrator.sh` (the serve san suite covers the changed
  code paths under ASan/UBSan) and every real-weight run (hard gate).
- Mutation check: reverting the `model.cpp` MTP alignment makes `prefill_cancel_auto` fail 3 checks
  (`mtp_len == pos`, `mtp_rows`).

## 4. Expected savings / effect (real workload; parent to confirm)

- **Visibility:** the 4 live cancels (req33/38/39/40) would have logged ≈ 375.6 s of prefill in `prefill_ms` /
  `cancelled_prefill_ms`, with prompt/path/forwarded tokens and reason. The summary would report actual prefill
  compute as 3,076 s instead of 2,700 s (+12.2 %).
- **Retry reuse, spec off:** unchanged mechanics (already kept). A retry of the same prompt continues on path a
  from the kept 20.9–23.0K tokens: ~100–113 s saved per retry at ~200 tok/s. The live log had no such retry. Admin
  vs client reason now shows which cancels were reload-driven (req33 suspected).
- **Retry reuse, spec auto:** the partial KV/GDP/MTP state is now kept and aligned, but on this base the next auto
  start still resets the slot, so **0 s saved until AutoSession prefix reuse lands** (sibling `perf-prefix-auto`).
  After that, the same 100–113 s per retry is the target. The new `prefix reset spec:auto common:N` event measures
  the loss in the meantime.

## 5. Risks

- **State after cancel.** KV, GDP and MTP rows end at `pos` (forward_end happens after the forward fully
  completed). With spec off, path a/b correctness after a partial prefill was already covered by
  `prefill_cancel` and is now also covered through Core and HTTP. Under auto the kept state is only described,
  never reused, on this base; `E.cached` is cleared at every auto start, so stale ids cannot mislead path a or
  routing beyond the next auto request.
- **Merge with `perf-prefix-auto`.** Both branches touch `Generator::start`'s auto branch and `AutoSession::start`.
  Conflicts should be small, but at merge:
  1. Keep the MTP-row alignment in the chunk loop.
  2. Replace my "clear `E.cached` at auto start" with the sibling's reuse logic, and keep its `common` telemetry.
  3. The auto resume path must truncate MTP rows to `R − 1` when the next prompt diverges at the kept position.
     After a cancel, `mtp_rows == pos`, and the last row pairs `hidden[pos−1]` with `prompt[pos]`.
- **Metric compatibility.** No existing field changed meaning for completed requests. For cancelled ones, fields
  that used to be 0/`-` now carry values. A consumer that averaged `prefill_tok_s` over all request events,
  cancelled ones included, will see cancelled prefills (partial-token rates) where it used to see 0s. Filter on
  `finish != "cancelled"` for completed-only rates. Summary totals keep their old meaning; the new fields are
  separate. `/admin/status` gains two `totals` keys (the GUI parses JSON generically).
- **Test env hook.** `NEMO_TEST_PREFILL_DELAY_MS` is read once in the Core constructor; unset it is a no-op
  (a captured int 0).

## 6. Parent verification (E4, real weights, under `tools/realrun_lock.sh`)

Run `nemo serve` with the user's config, on a test port (not 6366 if the live app holds it), `--log-file` in a
scratch dir. For `model.spec` = `off`, then `auto`:

1. Start a streaming chat request with a ≥20K-token prompt. Wait until `/admin/status` shows
   `request.phase=="prefill"` and `prefill_pos` ≈ 8–10K. Then `POST /admin/cancel`.
   - Expect a `request` event with `finish:"cancelled", cancel_reason:"admin", cancel_phase:"prefill"`, the real
     `prompt_tokens`, `path` `c` (off) / `s` (auto), `prefill_ms` ≈ elapsed, and `prefilled_tokens` ≈ `prefill_pos`.
   - Expect `prefix action:"cancelled_prefill"` with `cached == cached_tokens + tokens`, `reason:"admin"` and
     `us`; under auto also `mtp_rows == cached`.
2. Send the same request again and drop the client mid-prefill (close the socket).
   - Expect `cancel_reason:"client"`.
   - Off: `path:"a"`, `cached_tokens` = the kept prefix from step 1.
3. Send the same request non-streaming and let it finish.
   - Off: `x_nemo.prefix_path:"a"` with `usage.prompt_tokens_details.cached_tokens` = kept total, and prefill time
     cut by about kept/rate (~100 s per 20K tokens).
   - Auto: path `s`, full prefill, plus a `prefix action:"reset" spec:"auto" common:<kept>` line that quantifies the
     still-lost reuse.
4. `GET /admin/status`: `totals.cancelled == 2`, `totals.cancelled_prefill_ms` ≈ Σ step 1–2 `prefill_ms`.
   Graceful stop; the summary must show `cancelled_prefills == 2` and `cancelled_prefilled_tokens == Σ
   prefilled_tokens`. `prefill_ms` is unchanged in meaning (completed only).
5. Optional: measure the admin-reload cancel cost. Force-unload mid-prefill
   (`POST /admin/unload {"force":true}`) and expect `cancel_reason:"unload"` with `prefill_ms` = lost seconds.
   After the reload, the slot is empty (reload clears caches).

**Decision rule:** if steps 1–4 hold for both specs and step 3 (off) shows `cached_tokens` = kept with greedy
output identical to an uncancelled run, merge. Any `mtp_rows != cached` under auto, or a retry that is not path a
under off, blocks.

## 7. Refuted / adjusted premises and open questions

- **"ttft_ms for a cancelled prefill should be the elapsed time":** no token was produced, so `ttft_ms` stays 0.
  The elapsed prefill time goes in `prefill_ms`, which is the field that was missing. This keeps TTFT statistics
  honest.
- **"emit a phase-like prefill event on cancel":** not done. A `phase name:"prefill"` event for partial work would
  break the documented invariants (`Σ phase.tokens == summary.prefilled_tokens`, `phase.tokens == prompt_tokens −
  cached_tokens`). The extended `cancelled_prefill` prefix event carries the same data (`tokens, us, tok_s,
  reused, common, path`).
- **"fold cancelled prefill into summary prefilled_tokens/prefill_ms":** kept separate (additive
  `cancelled_*`) for compatibility.
- **"preserve partial KV under auto":** done and aligned. As the task expected, it brings no reuse until
  AutoSession supports prefix reuse.
- **Graceful admin reload** (wait for the active job instead of force-cancelling): **not implemented.** Reload is
  GUI-driven (`/admin/unload {"force":true}` + `/admin/load`). Waiting changes GUI behaviour and needs a timeout
  and force semantics. Follow-up: an `/admin/unload {"wait_s":N}` option, or a GUI that refuses reload while
  `request.phase=="prefill"` and `prefill_pos > X` unless confirmed. The new `cancel_reason:"unload"` plus
  `prefill_ms` makes the cost visible first.
- **Open:** whether live req33 was an admin cancel or a forced unload. The old log cannot say; the next run will.
  Also: the cancel granularity is one prefill chunk (64 tokens ≈ 0.3 s on real weights); not measured here.
