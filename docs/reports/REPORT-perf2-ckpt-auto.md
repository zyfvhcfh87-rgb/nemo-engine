# REPORT-perf2-ckpt-auto: GDP prefix checkpoints under `--spec auto`

Branch `perf2-ckpt-auto` (base `main` 9de2161). Everything was built and tested on synthetic
mini-models. No real weights were loaded and no real-weight binary (`nemo`, `nemo serve`, the app)
was run. The real-weight A/B is in §7, for the parent to run under `tools/realrun_lock.sh`.

## 0. Hard gates (repeated from the brief; followed at every step)

- This Mac has a 64 GB unified pool and the user forbids loading full model weights in
  tests/benchmarks. Never run `nemo`, `nemo serve`, `nemo bench`, `nemo chat`, `nemo eval`,
  `nemo vision`, `build/NemoEngine.app`, or anything that reads real weights (`~/nemo-engine/weights`,
  `~/Library/Application Support/NemoEngine`, `~/.cache/nemo-engine`, `~/Library/Logs/NemoEngine`) or
  `.realrun.lockdir`. Never touch port 6366. No real-weight or live-model runs. The repo's existing
  synthetic test suites (tiny generated models, synthetic test servers) are allowed;
  `make -f tests/diag.mk nemo -j6` compile-only is allowed.
- Touch ONLY the worktree `/Users/razvan-constantinbotezatu/nemo-engine-perf2-ckpt-auto` on branch
  `perf2-ckpt-auto`. Do not modify the main checkout, other worktrees, live app dirs, live config, or
  shared scratch outside `~/.hermes/cache/scratch/nemo-perf2/impl/ckpt-auto/`.
- Preserve existing defaults and bitwise/greedy identity unless explicitly asked. New behavior is
  opt-in via the existing `--prefix-checkpoints N` (default 0) or a new flag/config key that defaults
  to off. If the brief's premise is wrong, say so in the report and fix the real issue instead.
- If a CLI flag or `model.advanced.*` config key is added or changed, update the GUI contract in the
  same commit (`gui/Sources/NemoKit/EngineArgs.swift` `commonFlags` / `advancedConfigKeys`,
  `gui/Sources/NemoKit/Config.swift`, `docs/design-gui-app.md` §4 advanced paragraph in exact order)
  and run `cd gui && swift test`.
- Run the synthetic suites covering the change (opt + ASan/UBSan where practical). Commit everything
  on the branch and leave `git status` clean. Write this report. The final message names the commit
  hash, this report's path and the test results.

The only `nemo` binaries run here were the synthetic test servers that `tests/test_serve.py` starts
on tiny generated models (`build/serve/*/cpu`, port 0). `make -f tests/diag.mk nemo -j6` was compile
only. The scratch logs are in `~/.hermes/cache/scratch/nemo-perf2/impl/ckpt-auto/`.

## 1. Result

`--prefix-checkpoints N` / `model.advanced.prefix_checkpoints` (0–64, **default 0 = off**) now also
works under `nemo serve --spec auto`. No flag or key was added and its range is unchanged. Before this
branch, under `--spec auto` the option was ignored with the warning "prefix checkpoints need
--spec off". With N > 0:

* the auto prefill (cold, path `a`, `b` or `k`) saves checkpoints at the same structural points as
  the plain path: the system head (first `[INST]`), the last two message starts, and the tail chunk
  boundary. It uses the same planner, so every split is legal on Metal;
* a prompt that diverges *inside* the previous prompt rolls back to the deepest checkpoint inside
  the common prefix (`x_nemo.prefix_path = "k"`, log `prefix {action:"rollback_checkpoint", cached,
  common, to}`). Only the rest is prefilled, through `AutoSession::start`'s resume contract, so MTP
  rows, drafts and the speculative decode carry on as after a cold prefill;
* paths `a` (strict extension) and `b` (prompt starts with the previous prompt, or a regenerate)
  keep priority. Path `b` wins over `k` whenever its snapshot is at least as deep. With no checkpoint
  inside the common prefix the reset (path `c`) runs exactly as before.

With N = 0 the auto branch runs the same code as before: same paths, buffers, events and outputs. The
`--spec off` behavior is also unchanged, apart from the fix in §2.6. That fix only changes which path
an already corrupting request takes.

**Identity.**
* CPU: after a path-`k` restore, the target KV, indexer, GDP state, `last_hidden`, logits, MTP
  KV/indexer and the MTP row count are bitwise equal to a cold auto prefill of the same prompt. The
  greedy and fixed-seed sampled transcripts that follow (with drafting) are identical.
* Metal: the same holds at chunk 8 (TB) and with the serve config (chunk 32, int8, wide, tensor
  units, min piece 16) when the pieces keep their kernel route. The one known caveat, shared with
  auto paths `a` / `b`, is in §8.1.

## 2. Design

### 2.1 What a checkpoint must hold under auto

A checkpoint at position P is a copy of the slot's GDP state, plus `last_hidden` (h_{P−1}) and the MTP
row count. KV and indexer rows `[0, P)` stay in place. Truncation below P invalidates the record, as
in the plain design. `AutoSession::start(prompt, first, reuse = P, …)` requires `pos == P`,
`last_hidden == h_{P−1}` and MTP rows `[0, P−1)` belonging to the prefix (`mtp_len ≥ P − 1`; it cuts
them to P − 1 and appends row P − 1 = (h_{P−1}, x_P) with the first new token).

The existing `mtp_len` field is **not** enough to decide that (premise adjusted, §8.2). Under
`--spec auto` a request that auto cannot take (an image prompt with embedding overrides) runs the
plain branch. `NemoModel::truncate` (plain path `b`) cuts only KV, indexer and position, a plain
path-`k` restore cuts the MTP rows only to the record's own count, and a plain prefill appends no MTP
rows. So once an auto request has built rows `[0, n0 − 1)`, a plain-saved record at P can report
`mtp_len ≥ P − 1` while the rows past the plain request's divergence point belong to the older prompt.

* **New record flag `mtp_rows`** (`PrefixCkpt`, `model.hpp:862`). It is set only by saves that
  `AutoSession::start` makes in lockstep with its MTP appends (`prefix_checkpoint_save(slot, true)`).
  A refresh with `mtp_rows = true` (same position, same tokens) re-reads the current MTP count and
  marks the record resumable.
* **`prefix_checkpoint_resumable(slot, i)`** (`model.cpp:2451`) = valid && (no MTP head || (`mtp_rows`
  && `mtp_len ≥ pos − 1`)). `prefix_checkpoint_find(slot, max_pos, resumable = true)` only returns
  such records. Plain-saved records stay usable by the plain path, as before.
* `mtp_truncate` still lowers each record's count, so a cut below P − 1 makes the record
  non-resumable instead of wrong.

### 2.2 Capturing checkpoints during the auto prefill

`AutoSession::start` gained an optional `const CkptPrefillPlan* ckpt` (`model.hpp:1054`,
`model.cpp:2915`). Without it nothing changes. With it:

1. The plan is validated before the slot is touched. `NemoModel::split_forward_ranges`
   (`model.cpp:2547`, factored out of `prefill_split` with identical validation) turns
   `[R, n)` + `splits` into the forward ranges. A plan with splits or saves on a zero-length prefill
   throws `invalid_argument`.
2. A save at R (a hinted boundary that equals the reuse point) is taken before the first forward, once
   the MTP rows are cut to R − 1.
3. Every other save is taken right after the forward that ends there **and** after that forward's MTP
   rows (`append_rows`), so the record holds rows `0 … P − 1` (`mtp_len = P`). That is the same row
   count a fresh auto prefill has at that boundary, and it is resumable.
4. An interrupted forward (serve cancel / SIGTERM through the tracer's stop hook) still appends its
   MTP rows (existing behavior), but saves no checkpoint at its end.
5. Without an MTP head the auto path is `prefill_split` with the same plan, exactly as plain.

The plan comes from the same helpers the plain branch uses, now shared static functions in
`engine_host.cpp:1209–1240`: `touch_hinted_checkpoints` (LRU-touch hinted records at or before the
reuse point, so the shared head is not evicted), `checkpoint_plan` (`plan_checkpoint_prefill` with
the backend's `split_min_piece` and `kPrefixCkptTailMin = 8`), and `emit_prefix_ckpt` (the unchanged
`prefix_ckpt` event). The plain branch was rewired to these helpers with no behavior change.

### 2.3 Reuse decision under auto (`Generator::start_auto`, `engine_host.cpp:1443`)

The order is a → b → k → c, as in the plain branch:

* **a**: unchanged (the prompt strictly extends the cache and the parked MTP rows cover it).
* **b**: unchanged conditions, plus `common ≥ L` (§2.6).
* **k** (new, only with `ckpt_on = prefix_rollback && prefix_checkpoint_capacity() > 0`):
  1. The candidate is the deepest *resumable* record ≤ min(common, |prompt| − 1, pos, |cached|), so
     at least one token is forwarded and the first token is sampled from fresh logits.
  2. If path `b` qualifies and L ≥ the candidate's position, `b` runs (exactly as before).
  3. Otherwise: log `rollback_checkpoint`, `prefix_checkpoint_restore`, `cached.resize(P)`, and
     invalidate the auto snapshot if P < L (rows `[P, L)` get other ids).
  4. Then `reuse = P`, `ckpt_reused += P`, `prefix_path = 'k'`.
* **c**: unchanged.

`AutoSession::start` then resumes at `reuse` with the plan for `[reuse, |prompt|)`. Every prefill
under `ckpt_on` (cold, a, b, k) saves checkpoints, so the next divergent request has restore points.
A regenerate (`reuse == |prompt|`) forwards nothing and saves nothing.

### 2.4 Isolation from the verify scratch and the prefix bank

The GDP store layout with `--spec auto` and N > 0 (n slots) is:

| store slots | use |
|:--|:--|
| `[0, n)` | live state |
| `[n, 2n)` | verify scratch (`snapshot_gdp` / `restore_gdp`, MTP verify) |
| `[2n, 2n + nN)` | prefix checkpoints, `2n + s·N + i` |
| `(2 + N)·n + s` | auto prefix bank (`gdp_prefix_bank`, path `b`) |

None of these overlap. `test_prefix_ckpt_auto_config` checks `n_slots = 2n + nN + n`. A restore drops
a pending verify capture of the same slot (existing behavior). Speculative decode after a prefill only
truncates at or above the prompt length (`rollback_verify`), so it never invalidates a checkpoint
inside the prompt. Its `mtp_truncate` calls stay ≥ |prompt| − 1 ≥ P − 1, so records stay resumable.
The orchestrator test restores a checkpoint after a drafted decode (with verify rollbacks) and checks
the resume is bitwise.

### 2.5 Cancel mid-prefill

The serve cancel keeps `cached = prompt[0, p)` for auto when the MTP rows cover it (existing
`session.cpp` rule). Checkpoints saved before the cancel stay valid, because they sit below p and
nothing truncated them. The retry of the same prompt takes path `a` from p. A different prompt that
diverges below p takes path `k` from the deepest record inside the new common prefix. Both are tested
against a cold prefill (§4).

### 2.6 A real issue found (both spec modes): stale snapshot after a cancelled path-`k` prefill

A path-`k` restore to P < L (L = the snapshot length, i.e. the previous prompt) rewrites rows
`[P, …)`, but the snapshot stayed marked valid. If that prefill is cancelled at p ≥ L, the session
keeps `cached = new_prompt[0, p)`. A later prompt that extends the *old* prompt then passed every
path-`b` check (`snap.ids` prefix, `|cached| ≥ L`, `pos ≥ L`). It would restore the old GDP state over
KV rows `[common, L)` that hold the other prompt's tokens. That is silent cache corruption. It existed
in the merged `--spec off` code and would have existed in the new auto path `k`.

The fix applies to both branches:
* path `k` invalidates `E.snap` when P < L (`engine_host.cpp:1335`, `:1505`);
* path `b` additionally requires `common ≥ L` (`:1305`, `:1473`), as a guard against any other way
  of reaching that state.

`test_prefix_ckpt_auto_cancel` covers both spec modes. Variant 1 checks that the request takes path
`k`, not `b`, and that its logits are bitwise equal to a cold prefill.

### 2.7 Scope decisions

* **Chat.** `--prefix-checkpoints` stays serve-only (`nemo chat` still rejects it). Chat turns always
  strictly extend the cache (path `a`), and chat runs with `prefix_rollback = false`. Checkpoints
  would never be restored there and would only cost memory.
* **`--prefix-persist`.** Checkpoints are not persisted, in either spec mode. The persisted state is
  the plain prefix snapshot only, and `save_prefix` already skips `spec != off`. After an idle
  unload / reload under auto, the first request is a cold prefill that re-creates the checkpoints.
* **`mtp` / `lookup` spec modes.** They are still unsupported: the option is ignored with the warning
  "prefix checkpoints need --spec off or --spec auto: disabled" (`engine_host.cpp:975`).
* **Telemetry change (additive).** `last_common_` is now set by the auto branch too. Under auto, the
  `common` field of the cancel event used to be 0; it now reports the real common prefix, as in
  plain mode.

## 3. Changes

| file | change |
|:--|:--|
| `src/core/model.hpp:663–699`, `:862`, `:1047–1054` | `prefix_checkpoint_save(slot, mtp_rows = false)`, `prefix_checkpoint_find(…, resumable = false)`, `prefix_checkpoint_mtp_len`, `prefix_checkpoint_resumable`, `split_forward_ranges`; `PrefixCkpt::mtp_rows`; `AutoSession::start(…, const CkptPrefillPlan* ckpt = nullptr)`; GDP layout comment includes the prefix bank |
| `src/core/model.cpp:2395–2480` | save / refresh with `mtp_rows`, resumable rule, resumable find, `mtp_len` accessor |
| `src/core/model.cpp:2530–2570` | `prefill_split` → `split_forward_ranges` (same validation, plus `p0 < 0 \|\| end ≤ p0`) |
| `src/core/model.cpp:2915–3042` | `AutoSession::start`: plan validated before reset; planned forward ranges; save at R and after each planned forward + its MTP rows; no-MTP branch uses `prefill_split` |
| `src/app/engine_host.cpp:787`, `:975` | allocate checkpoints for `plain_decode \|\| spec == "auto"`; warning text |
| `src/app/engine_host.cpp:1209–1240` | shared `touch_hinted_checkpoints` / `checkpoint_plan` / `emit_prefix_ckpt` (plain branch rewired, same behavior) |
| `src/app/engine_host.cpp:1305`, `:1335` | plain path `b`: `reuse ≥ L`; plain path `k`: invalidate snapshot when P < L (§2.6) |
| `src/app/engine_host.cpp:1443–1565` | `start_auto(prompt, reuse, hints)`: path `k`, `common ≥ L` guard, plan for every prefill, `last_common_` |
| `src/app/engine_host.hpp` | `start_auto` signature; `Opts::prefix_checkpoints` / hints comments |
| `src/main.cpp`, `src/server/config.cpp`, `src/server/session.cpp` | help and comments: "spec off or auto" |
| `tests/auto_ckpt_check.hpp` (new) | shared CPU/Metal check `auto_ckpt_matches_fresh` (§4) |
| `tests/auto_resume_check.hpp` | `resume_vs_fresh(…, ckpt)` passes a plan to the resumed start |
| `tests/test_orchestrator.cpp:2473` | `test_auto_prefix_ckpt` |
| `tests/test_metal_equiv.cpp:2836` | `test_metal_auto_prefix_ckpt` (TB + serve config + informational caveat) |
| `tests/test_serve.cpp:1484`, `:5176–5400` | `init_engine_auto(…, prefix_checkpoints)`, `run_trio`, `prefix_ckpt_auto_session`, `prefix_ckpt_auto_cancel`, `prefix_ckpt_auto_config` |
| `tests/test_serve.py:1682` | `t_prefix_ckpt` adds a `--spec auto --prefix-checkpoints 3` server run |
| `docs/serve-api.md` | `prefix_path` `k` and the key row cover spec auto; new paragraph "Prefix checkpoints under `model.spec: auto`" |
| `docs/design-gui-app.md` | §4 advanced paragraph: description of `--prefix-checkpoints` (spec off or auto); order unchanged. "Prefix reuse" row mentions path `k` |
| `gui/Sources/NemoKit/Config.swift` | comment only: "(spec off / auto, 0–64)" |
| `tools/prefix_ckpt_ab.py` | docstring: also for `--spec auto` |
| `docs/reports/README.md` | row for this report |

GUI contract: no flag or key was added, renamed, re-typed or re-ranged. `EngineArgs.swift`
(`commonFlags` / `advancedConfigKeys`) already carries `--prefix-checkpoints` /
`prefix_checkpoints` and needed no change. The `Config.swift` comment and the §4 description were
updated, and `swift test` was run (§4).

## 4. Tests (synthetic only) and results

**Shared check `auto_ckpt_matches_fresh`** (`tests/auto_ckpt_check.hpp`), run on CPU (both synthetic
MTP heads) and on Metal. Each case compares against a fresh `AutoSession` prefill of the same prompt:
KV, indexer, GDP, `last_hidden`, logits, MTP KV/indexer, MTP row count, plus the decoded transcript.

| case | what it checks |
|:--|:--|
| p | a planned prefill is bitwise equal to an unplanned one; one record per planned save, all resumable |
| k (greedy) | after a drafted decode with verify rollbacks: restore the deepest record ≤ c2, resume with a plan, compare with a fresh prefill |
| kk | a second divergence restores from the records of the first resumed prefill |
| k (sampled) | seeds 42 / 43: same sampled transcript as fresh |
| b after k | snapshot → decode → checkpoint save/restore → `restore_prefix` resume == fresh (the two mechanisms don't disturb each other) |
| n | negative control: restoring without the GDP copy is detected |
| r | plain-saved records are not resumable; an `mtp_rows` refresh makes them resumable; `mtp_truncate` below P − 1 makes them non-resumable |
| i | interrupt: stop after the first save past the restore point; resume from the restore point and from the new record == fresh |
| x | plan contract: zero-length plans with saves throw before any state changes |

**Engine level** (`tests/test_serve.cpp`; real `Engine` / `Generator`, synthetic model):

* **`prefix_ckpt_auto_session`** uses three engines: E (auto, N = 3), R (auto, N = 0) and P (off,
  N = 3).
  * A conversation script gives paths `c k k k b b c` under E.
  * E's logits are bitwise equal to R's (cold reference) and to P's, and the greedy replies are equal.
  * Restores = 3, `ckpt_reused` = 152, drafted tokens > 0 (11), so the speculative decode ran
    after the restores.
  * A sampled request after path `k` equals the cold run for each seed.
* **`prefix_ckpt_auto_cancel`** runs for `off` and `auto`.
  * Q2 is cancelled mid-prefill at 136. The snapshot is invalidated, and the records are exactly
    {40, 88, 120}.
  * Variant 0: the retry takes path `a` (136) and matches cold. A later divergence at 100 takes
    `k` (88) and matches cold.
  * Variant 1: Q1 + 5 tokens takes `k` (40), not the corrupting `b` (§2.6), and matches cold.
* **`prefix_ckpt_auto_config`** (auto, N = 4):
  * `n_slots = 7` (slots = 1);
  * checkpoint bytes are as configured;
  * `gpu_memory().caches ≥ gdp_bytes`;
  * `mtp` / `lookup` get capacity 0.

**HTTP** (`tests/test_serve.py::t_prefix_ckpt`, synthetic CPU `nemo serve` on port 0).
* Three servers: `--spec off` N = 0, `--spec off` N = 3, `--spec auto` N = 3.
* Auto N = 3 shows paths `c k k k` with the same `cached_tokens` as off N = 3: 0/372, 349/373,
  301/367, 301/364.
* `same_ids` holds against off N = 0, the events are present, the "disabled" warning is absent, and
  `/admin/config` reports `spec auto`.

**Metal** (`test_metal_auto_prefix_ckpt`):
* (A) TB, chunk 8: all cases bitwise.
* (B) serve config (chunk 32, int8, wide, tensor units, min piece 16): all cases bitwise.
* Informational caveat run (prompt 96 with hints {50, 75}, restore at 50, then a 112-token prompt):
  * the trunk state and logits are bitwise equal (CHECKed);
  * the MTP rows are not bitwise equal (printed, expected with tensor units; §8.1);
  * the 12-token greedy transcript is identical.

**Suite results** (this branch, final tree):

| command | result |
|:--|:--|
| `make -f tests/diag.mk nemo -j6` | builds clean (compile only, not run) |
| `tests/run_orchestrator.sh all` | opt: 27/27 tests, 463 checks, 0 failed; ASan + UBSan: 27/27, 463 checks, 0 failed (new test passes in both, 2.8 s / 13.9 s); exit 0 |
| `tests/run_metal.sh all` | opt: 32/32 tests, 344 checks, 0 failed; ASan + UBSan: 32/32, 344 checks, 0 failed (new test passes in both, 4.7 s / 5.9 s); exit 0 |
| `tests/run_serve.sh opt` | unit: 43 tests, 1857 checks, 0 failed; `test_serve.py (opt)`: 26 tests, 458 checks, 0 failed; exit 0 |
| `tests/run_serve.sh san` | ASan + UBSan unit: 43 tests, 1857 checks, 0 failed; `test_serve.py (san)`: 26 tests, 458 checks, 0 failed; no sanitizer reports; exit 0 |
| `cd gui && swift test` | 130 XCTest tests, 1 skipped, 0 failures |
| `make -f tests/kvsam.mk test-kvsam test-kvsam-san` (extra; KV / sampler / MTP verify units, code not changed here) | 19/19 tests, 18628 checks, 0 failed, opt and ASan + UBSan |

## 5. Memory

One checkpoint is one GDP slot: 31,653,888 B = 31.65 MB (30.2 MiB) on the real model. Under
`--spec auto` the store already holds the live, verify-scratch and prefix-bank slots
(3 × 31.65 MB = 95.0 MB per KV slot). Checkpoints add N × 31.65 MB per KV slot:

| N | added per slot | GDP total per slot under auto | `slots = 2` added |
|--:|--:|--:|--:|
| 0 | 0 | 95.0 MB | 0 |
| 2 | 63.3 MB | 158.3 MB | 126.6 MB |
| **4** | **126.6 MB** | **221.6 MB** | 253.2 MB |
| 8 | 253.2 MB | 348.2 MB | 506.4 MB |

* **Counted:** `GdpStateStore::reserved_bytes`, so the load-time arena clamp (planned bytes = KV +
  indexer + GDP reserved), the `init` event's `prefix_checkpoints.bytes`, `gdp_bytes` and
  `gpu_memory().caches` all include the checkpoints (tested) and the prefix bank.
* **Not counted:** the server's `arena_mb: "auto"` estimate (`auto_arena_mb`, `server/config.cpp`)
  plans 60 MiB of GDP per slot. It already omits the auto prefix bank, and it omits the checkpoints
  too. At N = 4 and `slots = 1` the gap is ≈ 157 MB (0.6 % of a 24 GiB arena). This branch does not
  change it. If the `budget-exact` stream rewrites the estimator, it should add
  (N + [spec == auto]) × slots × 31.65 MB. The GUI MemoryEstimator does not model checkpoints and was
  not touched.

Per-request cost, unchanged from the plain design:
* ≤ 1 GDP copy (~0.1–0.2 ms) per new checkpoint;
* ≤ 3 extra forward boundaries (pieces ≥ 16 tokens on Metal).

Under auto each extra boundary also splits that forward's MTP append into two batches. The cost is
not measured on real weights; it is an A/B item (§7).

## 6. Expected real-weight gains vs the live trace

The live-trace resets (server REPORT §3.2, REPORT-perf-prefix-ckpt §5) are prompts that diverge
*inside* the previous prompt at a large common prefix. Under `--spec auto` after perf-prefix-auto,
those requests take path `c`: a full prefill (with MTP rows) of 20–37K tokens. This branch turns them
into path `k`. The estimates below assume the same request pattern replayed under `--spec auto
--prefix-checkpoints 4`, and prefill at ≈150–200 tok/s.

| case | common | lost under auto today (≈ as under off) | with checkpoints | expected saving |
|:--|--:|--:|:--|--:|
| req2 | 770 | 5.4 s | only if a head/tail record lies ≤ 770 | 0–5.4 s |
| req5 | 19,849 | 136.0 s | head checkpoint ≈ 19.84K (first `[INST]`) | ≈ 136 s |
| req6 (2-token tail) | 31,149 | 211.2 s | tail checkpoint of req5's prefill at ≥ end − 71 | ≈ 210.7 s |
| req7 | 19,849 | 114.5 s | head checkpoint | ≈ 114.5 s |
| req32 | 19,840 | 96.7 s | head checkpoint | ≈ 96.7 s |
| **subtotal (completed)** | | **563.8 s** | | **≈ 558–564 s (9.3 min)** |
| cancelled req33 | 19,840 | 97.2 s | head checkpoint; a same-prompt retry takes path `a` from the cancel point (§2.5) | ≈ 97 s |
| req36 / req37 (37K, were path `s`) | ? | 373.1 s total before perf-prefix-auto | path `a`/`b` where they extend the previous prompt (perf-prefix-auto); where they diverge inside it, `k` from the deepest record | ≈ 100–135 s per divergent turn past the 19.8K head; more for divergence after a message-start record |

These numbers come from the reports, not from a new measurement. The live logs were not opened (hard
gate). The common prefix of req36/37 is not recorded in the reports read here; the §7 replay measures
the auto case directly.

The checkpoints only exist if an earlier prefill in the same slot passed those positions and the slot
was not truncated below them since. Under auto the head record is created by the first cold prefill
and refreshed by every later prefill that crosses it (paths `a`, `b`, `k`). It is LRU-touched when
hinted, so the message records do not evict it. The decode-side gain of `--spec auto` (MTP drafts,
4–6 %) is kept: after a restore, the MTP rows are exactly those of a fresh prefill (CPU bitwise;
Metal see §8.1).

## 7. Parent verification

**Synthetic** (no weights; what was run here):

```bash
make -f tests/diag.mk nemo -j6        # compile only
tests/run_orchestrator.sh all         # CPU: test_auto_prefix_ckpt (+ the existing prefix/auto tests)
tests/run_metal.sh all                # Metal: test_metal_auto_prefix_ckpt
tests/run_serve.sh opt                # unit prefix_ckpt_auto_* + HTTP t_prefix_ckpt (off N=0/3, auto N=3)
tests/run_serve.sh san                # the same under ASan + UBSan
(cd gui && swift test)
# only the new serve units:
make -f tests/serve.mk test-serve-bin && build/test_serve build/serve/ck prefix_ckpt_auto_session prefix_ckpt_auto_cancel prefix_ckpt_auto_config
```

**Real weights (parent only, one run at a time, never port 6366).** Use the same build and flags for
both runs; only N differs. The replay (`tools/prefix_ckpt_ab.py`) sends cold / tail2 / head / mid
steps (see its docstring). Add the usual `--ctx` / `--arena-mb` / config for that run.

```bash
# A: spec auto, N = 0 (today's auto: c c c c expected)
tools/realrun_lock.sh bash -c '
  build/nemo serve --weights-dir ~/nemo-engine/weights --spec auto --prefix-checkpoints 0 --port 6399 \
      --log-file /tmp/pfxa_n0.jsonl > /tmp/pfxa_n0.out 2>&1 & S=$!
  until curl -s http://127.0.0.1:6399/health | grep -q ready; do sleep 2; done
  python3 -I tools/prefix_ckpt_ab.py --port 6399 --system-words 15000 --max-tokens 16 > /tmp/pfxa_n0.ab.jsonl
  kill -TERM $S; wait $S'
# B: spec auto, N = 4
tools/realrun_lock.sh bash -c '
  build/nemo serve --weights-dir ~/nemo-engine/weights --spec auto --prefix-checkpoints 4 --port 6399 \
      --log-file /tmp/pfxa_n4.jsonl > /tmp/pfxa_n4.out 2>&1 & S=$!
  until curl -s http://127.0.0.1:6399/health | grep -q ready; do sleep 2; done
  python3 -I tools/prefix_ckpt_ab.py --port 6399 --system-words 15000 --max-tokens 16 \
      --compare /tmp/pfxa_n0.ab.jsonl > /tmp/pfxa_n4.ab.jsonl
  kill -TERM $S; wait $S'
```

Accept when all of the following hold:
1. **Paths.** B shows `c k k k`.
   * Step 2 (tail2): `cached_tokens` in [|P1| − 73, |P1| − 2].
   * Steps 3–4: `cached_tokens` ≥ the head (first `[INST]`).
   * A shows `c c c c`, or `b` where the prompt starts with the previous one.
   * B's log has `prefix {action:"rollback_checkpoint"}` events and `prefix_ckpt` events with
     `path:"k"`, and no "prefix checkpoints need" warning.
2. **Prefill time.**
   * B's `ttft_ms` on steps 2–4 is ≲ 1–2 s, against A's ~100–135 s each.
   * B's step 1 is within noise of A's step 1 (split + copy overhead; `save_ms` ≤ ~1 ms per save).
3. **Greedy ids.**
   * Step 1: `same_ids: true` (with the last-piece rule the cold auto prefill is bitwise in A and B).
   * Steps 2–4: `same_ids` is expected true. A mismatch there is a near-tie flip from the re-chunked
     tail or from different MTP drafts changing the verify batch shapes (§8.1). Confirm any mismatch
     with `--logits-dump` / `tools/logits_cmp.py` on the first token before calling it a bug.
4. **Decode speed.** `decode_tok_s` and the drafted/accepted counts in B's steps 2–4 are within noise
   of A's. This shows the MTP head resumed with valid rows.
5. **Memory.** `init.prefix_checkpoints.bytes` = 126.6 MB. Peak footprint ≤ A + ~130 MB, with no swap
   growth.
6. **Short path-`a` turns.** A 3–4-turn spliced conversation under A and B gives the same
   `prefill_ms` within noise. This measures the cost of the hint splits plus the split MTP appends on
   short tails.

Optional:
* Run the same pair with `--spec off` (REPORT-perf-prefix-ckpt §6) to confirm the off path is
  unchanged.
* Replay the live 37-request trace under `--spec auto --prefix-checkpoints 4`: the §6 resets should
  become `rollback_checkpoint` with `to` ≈ 19.84K and ≈ 31.1K.

## 8. Risks, premises, open questions

### 8.1 Risks

1. **Metal MTP-row rounding after a restore.** The target trunk (KV, indexer, GDP, logits) after
   restore + tail is bitwise equal to a cold prefill whenever the planner keeps every piece on its
   route class (tested). The MTP rows of the re-prefilled tail are appended in different batches
   than in a cold prefill. When one of those batches crosses the 16-row tensor-unit threshold
   differently, the MTP rows round differently.
   * This affects drafts only. The first token and the target logits are unaffected.
   * Greedy output can still differ through near-tie flips, because different drafts give different
     verify batch shapes. Sampled output on Metal can differ for the same reason.
   * This is the same caveat auto paths `a` / `b` already carry (REPORT-perf-prefix-auto). The
     synthetic caveat run kept a 12-token greedy transcript identical.
   * On CPU everything is bitwise.
2. **Plain records on auto loads.** These are excluded from auto path `k` by the `mtp_rows` flag
   (§2.1). An auto record whose MTP rows were cut below P − 1 is skipped, not misused (case `r`).
3. **Merge conflicts.** Other perf2 streams edit `Generator::start` / `start_auto` (prefix-spill,
   reload-drain) and `auto_arena_mb` (budget-exact). Everything here sits in the new path-`k` branch,
   the `ckpt_on` / `plan_on` blocks, the shared helpers, and the two guards of §2.6.
4. **Telemetry.** Under auto the cancel event's `common` is now real instead of 0 (§2.7). Dashboards
   that filtered on `common == 0` for auto would change.
5. **Hint heuristics** are structural and unchanged from the plain design.

### 8.2 Refuted or adjusted premises

1. **"Records already track `mtp_len`; the bookkeeping is there for a spec extension"**
   (REPORT-perf-prefix-ckpt §7.1 #3). This is necessary but not sufficient. A count cannot tell
   prefix rows from stale rows left by plain paths on an auto-built slot, hence the `mtp_rows` flag
   and the resumable rule (§2.1).
2. **"The auto path uses the same GDP scratch for verify; checkpoints might collide with the snapshot
   bank."** They do not. Verify scratch, checkpoints and the auto prefix bank are three disjoint
   regions of one `GdpStateStore` (§2.4, tested by slot count and by case `b after k`).
3. **"Restore must truncate MTP rows to R − 1?"** The restore cuts the rows to min(current, saved),
   and `AutoSession::start` cuts them to R − 1 and appends row R − 1 with h_{R−1} in the first
   resumed batch, as for paths `a` / `b`. No extra truncation was needed.
4. **"Extend to serve/chat."** Chat gains nothing (§2.7). The option stays serve-only.
5. **Names in the brief.** `checkpoint_capture`, `rollback_to_checkpoint` and `CheckpointRecord`
   do not exist. The code uses `prefix_checkpoint_save` / `prefix_checkpoint_restore` /
   `NemoModel::PrefixCkpt`.
6. **The real issue found:** the stale-snapshot path-`b` corruption after a cancelled path-`k`
   prefill (§2.6). It was latent in the merged `--spec off` code and is fixed in both branches.

### 8.3 Open questions for the parent

* **Default.** Keep 0 in this merge. After the §7 A/B, consider 4 for serve (off and auto):
  126.6 MB per slot recovers ≈ 560 s on the live trace pattern.
* **`arena_mb: "auto"`** should add (N + [spec == auto]) × slots × 31.65 MB. Leave this to the
  `budget-exact` stream.
* **Persisting checkpoints** with `--prefix-persist` (and the auto snapshot) would make the first
  divergent request after an idle reload cheap. Out of scope here: it needs a format change.
