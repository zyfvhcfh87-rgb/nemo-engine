# REPORT-perf-prefetch-mtp: selective prefill prefetch, first-MoE cross-chunk prefetch, cache-only `mtp_append`

Branch `perf-prefetch-mtp` (base `main` 09ed57e). This is item 4 of the 2026-12-19 live-serve performance audit
(SYNTHESIS §4 P1-7; prefill REPORT §2.a/§2.b, levers 2b and 4; cross-check P0-3 and P2-5).

**Status:** implemented and verified on synthetic models only. Every new behaviour sits behind a flag whose
default is the old behaviour. **Real-weight numbers are pending the parent run** (§6). No real weights were
opened or run on this branch.

## 1. Summary

| lever | flag (CLI) / `EngineConfig` | default | effect on outputs | expected real-text gain (unverified) |
|---|---|---|---|---|
| Selective prefill lookahead: count per-expert votes across the chunk; prefetch only experts with ≥ N votes, and/or the top-B by votes | `--prefetch-vote N`, `--prefetch-top-b B`, `--prefetch-vote-min-n M` / `prefetch_vote`, `prefetch_top_b`, `prefetch_vote_min_n` | 0 / 0 / 16 (plain union) | none: IO scheduling only; logits bitwise equal (tested) | 0 to +25% prefill tok/s on the 32K real prompt, **sign unknown** (§5.1) |
| First-MoE cross-chunk prefetch: prefetch the previous prefill chunk's first-MoE-layer routing at the start of the next forward | `--prefetch-first-moe on\|off` / `prefetch_first_moe` | off | none: IO only (tested) | ≈ 0 at 22 GiB (§5.2, a refuted premise) |
| Cache-only `mtp_append`: wk/wv/indexer-wk + cache appends only; one strided rmsnorm per input half | `--mtp-append full\|kv` / `mtp_append_kv_only` | full | MTP rows bitwise equal (tested, CPU and Metal) | +1–2% prefill under `--spec auto` / `mtp` only (§5.3) |

Debug observability: at `--log-level debug`, each `layer` event of kind `moe` now carries `cand`, `cand_hit`,
`vote_all[16]` and `vote_hit[16]`. `tools/prefetch_vote_replay.py` replays any vote threshold or top-B offline
from one debug run. `tools/prefetch_vote_ab.sh` is the parent-run real-weight A/B.

**Recommended defaults until the parent's A/B:** keep everything off. After the A/B:

- turn on `--mtp-append kv` if the `auto_kv` row is not slower (it is bitwise-safe);
- turn on a vote threshold only if it clears the ≥ 8% prefill rule in §6;
- leave `--prefetch-first-moe` off unless its row surprises.

## 2. Changes

| file:line | change |
|---|---|
| `src/core/model.hpp:217-247` | `EngineConfig`: `prefetch_vote`, `prefetch_vote_min_n` (16), `prefetch_top_b`, `prefetch_first_moe`, `mtp_append_kv_only`. Each is documented as IO-only or bitwise-equal. |
| `src/core/model.hpp:145-166` | `MoeWaveInfo`: `n_cand`, `n_cand_hit`, `vote_all[16]`, `vote_hit[16]`. Bucket b holds candidates with b+1 votes; the last bucket is ≥ 16. |
| `src/core/model.hpp:607-614` | `prefetch_filter_on(n)` / `first_moe_prefetch_on(n)` gates. `:578` `set_mtp_append_kv_only()` (lets tests A/B both paths on one model). `:664-667` `look_votes_`, `first_moe_votes_`. |
| `src/core/router.hpp:105-110`, `router.cpp:115-127` | `router::vote_select(votes, min_votes, top_b)`: experts with votes ≥ max(1, min_votes), capped at the top_b by votes (ties go to the lower id); returns ascending ids. With `(1, 0)` it returns exactly the old `std::set` union. |
| `src/core/model.cpp:1513-1534` | `moe_finish` lookahead: a vote vector replaces `std::set want`. Forwards with n ≥ `prefetch_vote_min_n` apply the filter when vote > 1 or top_b > 0; smaller forwards (decode n=1, verify n=2..8, short tail chunks) and the default settings take the union, as before. The ids passed to `arena_->prefetch` stay in ascending order. With `record_events` on, `look_votes_` keeps the votes. |
| `src/core/model.cpp:1547-1580` | Diagnostics: vote histogram vs the routed union per layer call. `prefetch_first_moe` also records the first MoE layer's routed-token counts for forwards with n ≥ min_n. |
| `src/core/model.cpp:1785-1806` | `forward()`: after `sync_all()` (the previous forward's pins are retired) and `wait_restore()`, a prefill-sized forward prefetches the remembered first-MoE set (same vote/top-B filter) before the embedding. Arena event `Prefetch` on that layer; `look_pred_` / `look_votes_` are recorded for the diagnostics. |
| `src/core/model.cpp:1417-1438` | `dsa_kv_rows()`: the cache-row subset of `dsa_mixer`, i.e. `mm_group{wk, wv, iwk}` → `dsa_kv_append` (+ `dsa_indexer_k_append`). |
| `src/core/model.cpp:2187-2245` | `mtp_append`: with `mtp_append_kv_only`, two `rmsnorm_strided` ops replace the 2n per-row `rmsnorm(1, D)` dispatches, and `dsa_kv_rows` replaces `dsa_mixer`. This drops wq, the iwp/iq_norm/iwq indexer query path, the indexer top-k, sparse MQA, wo and the `n·keys·4 B` scores staging. Both `sync_all()` calls are kept (§7). |
| `src/core/backend.hpp:265-270` | New op `Backend::rmsnorm_strided(n, D, stride, x, w, eps, out)`. The default is one `rmsnorm(1, D)` per row. |
| `src/core/backend_metal.mm:941-960`, `kernels/backend/glue_kernels.metal:273-284` | Metal `rmsnorm_rows_strided`: a copy of `rmsnorm_rows` with a row stride. Each row is computed by identical code, so it is bitwise one `rmsnorm_rows(n=1)`. The output is bound in/out so a staged copy keeps the gap bytes. |
| `src/diag/tracer.{hpp,cpp}` | `TimedBackend::rmsnorm_strided` forwards the call (kernel name `rmsnorm`). Moe `layer` events gain `cand`, `cand_hit`, `vote_all`, `vote_hit` when there are candidates. `src/diag/log.hpp` documents the fields. |
| `src/app/engine_host.{hpp,cpp}` | `Opts` and `parse_common_option`: `--prefetch-vote`, `--prefetch-vote-min-n`, `--prefetch-top-b`, `--prefetch-first-moe on\|off`, `--mtp-append full\|kv`. Validation (`:171-174`) and `EngineConfig` wiring (`:584-588`) are added. The `init` event logs `arena.prefetch_vote/_vote_min_n/_top_b/_first_moe` and `mtp.append`. `src/main.cpp` usage text. |
| `gui/Sources/NemoKit/EngineArgs.swift` | `commonFlags` gains the five flags, as required by the contract test against `parse_common_option`. No `model.advanced` config keys were added (see §8). |
| `tools/prefetch_vote_replay.py` | Offline replay: precision/recall per vote threshold and top-B (top-B approximate), lookahead layers and the first MoE layer reported separately, `--json`. |
| `tools/prefetch_vote_ab.sh` | Parent-run real-weight A/B (§6): `--dry-run`, refuses when weights are missing, all benches through `tools/realrun_lock.sh`. |
| tests | `tests/test_orchestrator.cpp` (new `test_prefetch_select`, an auto-session variant, kv-only guard); `tests/test_metal_equiv.cpp` (strided-norm op, Metal selective prefetch, kv-only guard at chunks 8 and 32); `tests/mtp_append_check.hpp` (`mtp_append_kv_only_matches`); `tests/test_diag.py` (`test_prefetch_vote_cli`). |

### Why the outputs cannot change

- **Prefetch policy.** Expert compute reads the same experts whether a span arrived by prefetch or by demand
  read; the wave path (`moe_finish`) holds and pins exactly the routed union. A prefetch never evicts a
  pinned, loading or held slot (`arena.cpp:586-621`), and a skipped or dropped prefetch only turns a later hit
  into a miss. The cross-chunk prefetch is issued after `sync_all()`, so no pins of the previous forward
  survive, and before any wave of this forward is open. Demote bookkeeping (`pf_keys_[layer]` → `end_layer`)
  is unchanged: the first-MoE prefetch registers its keys like any other prefetch and is demoted at that
  layer's `end_layer` if unused.
- **Cache-only MTP rows.**
  - K/V and indexer-key rows depend only on `attn_norm(mtp_linear([norm_e(e); norm_h(h)]))` → wk/wv/iwk
    (+ `ik_norm`).
  - `Backend::matmul_group` is bitwise the per-weight `matmul` whatever else is in the group (contract in
    `backend.hpp`; on Metal the group either takes the per-weight wide kernel or falls back to the per-weight
    loop when any member takes the MMA route).
  - `rmsnorm_strided` runs the same per-row code as `rmsnorm`.
  - Everything dropped feeds only the discarded attention output.

## 3. Tests (synthetic only) — commands and results

All runs below are on this branch with the final code. Suites that start `build/nemo` were run with a
throw-away `HOME`, because the CLI's default warm-start file is `$HOME/.cache/nemo-engine/arena-warmstart.bin`.
The diag suite does write that file: it appeared in the temporary HOME, and the real `~/.cache` was never
touched.

| command | result |
|---|---|
| `tests/run_orchestrator.sh opt` | **22/22 tests, 351 checks, 0 failed** (baseline before this branch: 21/21, 324) |
| `tests/run_orchestrator.sh san` (ASan + UBSan) | **22/22, 351 checks, 0 failed** |
| `tests/run_metal.sh opt` | **25/25 tests, 274 checks, 0 failed** |
| `tests/run_metal.sh san` | **25/25, 274 checks, 0 failed** |
| `HOME=$(mktemp -d) tests/run_diag.sh opt` | **14/14 tests, 667 checks, 0 failed** (includes the new CLI + replay test) |
| `HOME=$(mktemp -d) tests/run_diag.sh san` (ASan + UBSan, `--quick` subset incl. the new test) | **9/9 tests, 302 checks, 0 failed** |
| `make test-router` | **29/29 tests, 553 checks, 0 failed** (unchanged code path; `vote_select` is unit-tested in the orchestrator suite) |
| `make -f tests/serve.mk test-serve-bin && HOME=$(mktemp -d) build/test_serve build/serve/pfm/unit` | **26 tests, 1291 checks, 0 failed** (Opts / config round trip) |
| `cd gui && swift test --filter EngineArgsTests` | **7/7 passed** (the `commonFlags` contract against `engine_host.cpp`) |
| `make -f tests/diag.mk nemo` | builds `build/nemo`. Compile only; never run on real weights |
| `HOME=$(mktemp -d) tools/prefetch_vote_ab.sh --weights-dir build/diag/cpu --backend cpu --no-lock --prompt 96 --replay-prompt 64 --ctx 512 --arena-mb 1 --tokens 4 --reps 2 --out build/pfv_synth -- --chunk 16` | the script runs end to end on the synthetic CPU model (replay table, 9 variants × 2 reps, summary, ids identical in every row); `--dry-run` and the missing-weights refusal (exit 2, nothing run) were also checked |

### 3.1 What the new tests assert

- **`test_prefetch_select` (orchestrator, CPU sync path).** 40-token prompt at chunk 16 (forwards of 16, 16
  and 8 tokens) plus 6 decode steps, with a 40-slot arena (evictions):
  - (a) `vote_select`: thresholds, top-B tie-break by id, the cap as a no-op, empty input, union identity.
  - (b) Five settings: vote 2; vote 3 + top-B 8; top-B 4; first-MoE; vote 2 + top-B 12 + first-MoE +
    demote + 3 IO threads. All give logits **bitwise == the plain-union run**, with arena invariants clean,
    0 exhausted and 0 IO errors.
  - (c) Candidates (votes) are identical to the union run's predictions (router logits are bitwise equal). The
    engine's selection equals the histogram replay: `pred == Σ vote_all[b ≥ v−1]` and
    `pred_hit == Σ vote_hit[…]`, or `min(B, …)` with top-B. Small forwards keep the union.
  - (d) First-MoE: one `Prefetch` of the first MoE layer per qualifying forward after the first, each before
    that layer's `Fetch`. Its candidates equal the previous chunk's routed union.
- **Metal (deferred wave path).** Vote 2, top-B 6, first-MoE, demote and an async reader give a greedy
  transcript `==` and last logits bitwise `==` the default model, with one first-MoE prefetch. Clean arena, 0
  pinned slots after the run.
- **`mtp_append_kv_only_matches` (CPU, Metal at chunk 8, and Metal at chunk 32, i.e. ≥ 16-row batches on the
  tensor-unit threshold).** The REPORT-mtp-skip guard re-run with the kv-only path: first token, last logits,
  last hidden, main caches, 14 (resp. 44) MTP KV+indexer rows and the commit shape (5 rows in one call) are all
  bitwise equal to the old per-row `mtp_step`.
- **Strided norm op (Metal).** `rmsnorm_strided` vs per-row `rmsnorm`, both halves, with and without w, in
  place and out of place: 0 of 14,336 elements differ in bits.
- **`test_auto`.** On a second model with `mtp_append_kv_only` + vote 2 / top-B 6 / first-MoE / min_n 4, the
  greedy `AutoSession` transcript equals the golden one and the caches equal a fresh prefill.
- **`test_prefetch_vote_cli` (diag).**
  - Generated ids are identical for base, for vote 2 + `--mtp-append kv`, and for all flags + 3 IO threads.
  - The `init` event carries the knobs and their defaults.
  - Debug histograms are consistent and identical with and without the filter.
  - `prefetch_vote_replay.py --json` reproduces the engine's own vote-2 kept/hit totals exactly, and vote 1
    equals the candidate totals.
  - Bad values are rejected.

Synthetic output, for illustration only (random router, 40-slot arena):

```
vote 2            kept 1111 of 1197 candidates (recall 1056/1134 routed); issued 1759 vs 1845, misses 1293 vs 1332
vote 3 + top-B 8  kept  799 of 1197 (recall 756/1134); issued 1447 vs 1845, misses 936 vs 1332
first-MoE (union) first-MoE prefetches 1; misses 1319 vs 1332
```

These synthetic numbers say nothing about real text (§5).

## 4. Live evidence this targets

All figures from SYNTHESIS §1–2 and the prefill/cross-check reports.

- Live real-text prefill is SSD-bound. At 37K context and 22 GiB, each 64-token chunk reads 4.31 GB:
  - 377 demand reads (1.26 GB);
  - 484 useful prefetch reads (1.62 GB);
  - **429 wasted prefetch reads (1.43 GB, 33% of all bytes, ≈ 100 ms raw IO)**.
- Parent 8K real bench at 22 GiB: prefetch issued 128,627, wasted 49,579 (38.5%), hit 92.1%, 177/167 tok/s.
- `--no-prefetch` is worse (141 tok/s, 79.6% hit, 122,591 misses). Prefetch converts ~75K would-be demand
  misses into hits, and demand waves lose overlap without it. So the lever is precision, not removal.
- The lookahead target set was the union of every token's predicted top-10 over the chunk. With 64 tokens ×
  10 picks over ~164 routed experts per layer, the average routed expert is used by ~3.9 tokens, so many
  predicted experts rest on a single token's prediction.

## 5. Expected real-weight effect (inferred; the parent run decides)

### 5.1 Vote threshold / top-B

- **Byte saving.** A dropped wasted prefetch saves its read and also stops it evicting a useful expert. A
  dropped useful prefetch saves nothing: the same span is read later as a demand miss, now with exposed
  latency, which is exactly the `--no-prefetch` failure mode.
- **Best case.** All 1.43 GB/chunk of waste removed with no useful prefetch lost gives −33% bytes. SSD-bound
  tok/s then rises ~1.5× (201 → ~300 live, capped by the ~355 compute ceiling). The cross-check estimate of
  "70% of waste removed, ≤ 15% of hits lost" is −20 to −25% bytes, +25–33%.
- **What decides it.** The vote-1 share of the wasted targets versus of the useful ones. That is exactly what
  the debug replay measures (`replay.txt`, §6 step 1): read the `vote 2` row's `hits/union-pf` (useful targets
  kept) against `kept/union-pf` (all targets kept).
  - A threshold is promising only if it drops far more targets than hits, e.g. kept ≤ 75% while hits ≥ 92%.
  - If hits fall in step with kept, the threshold just recreates `--no-prefetch` partially; expect ≤ 0.
- **Targets vs reads.** Replay counts are prefetch *targets*. Most targets are already resident (a
  `prefetch_resident` touch, no read), so the real byte change shows only in the A/B's `pf issued` /
  `pf wasted` / `GB read` columns.
- **Top-B** caps targets per layer per chunk (~160–170 candidates). B ≤ ~32 will behave like no prefetch;
  the grid uses 64 and 96.

### 5.2 First-MoE cross-chunk prefetch — expected ≈ 0 at 22 GiB

The premise was that "the first MoE layer has no lookahead → its union is all misses". Its demand misses are
experts that are *not resident*. The previous chunk's first-layer union was touched one chunk ago: about 5.5K
slot touches (4,574 union + 912 prefetched per chunk) under an LRU of 7,067 slots, so it is almost always still
resident. Prefetching it is mostly a `prefetch_resident` MRU touch and cannot predict the new experts that miss.

It only helps when one chunk's touch set exceeds the arena. The synthetic 40-slot arena is such a case (misses
there fell 165 → 87), but 19–24 GiB is not.

The first layer's misses do matter: the cold-start breakdown in `docs/research/warm-start-arena-design.md` has
layer 5 (the first MoE layer) at 29% of decode misses and 41% of prefill misses. A real fix needs a real
predictor (open question 1). Keep the flag off; the A/B's `first` row confirms or refutes this.

### 5.3 Cache-only `mtp_append` — +1–2% prefill, `--spec auto` / `mtp` only

Per 64-row chunk this removes:

- 126 rmsnorm dispatches (~3–5 µs each, about 0.5 ms);
- the wq + iwp + iwq projections;
- one indexer top-k: 0.30 / 0.65 / ~1.0 / 3.35 ms at 8K / 32K / 37K / 128K;
- one split-K sparse MQA: ~0.65 ms;
- wo;
- `64·keys·4 B` of scores staging: 9.5 MB at 37K, 25.6 MB at 100K.

That is about 2–4 ms per chunk at 37–100K, against a ~318 ms live chunk, so +1–2% under `--spec auto`.
`--spec off` (the recommended serve setting) is unaffected. The prefill report bounded the whole of
`mtp_append` at ≤ 1–3%, so this cannot be large.

## 6. Parent verification (real weights; one process at a time; quiet box)

Build: `make -f tests/diag.mk nemo` on this branch. Then:

```bash
tools/prefetch_vote_ab.sh --dry-run          # review the plan: 1 debug replay run + 9 variants x 2 reps
tools/prefetch_vote_ab.sh                    # weights/ (or ~/nemo-engine/weights), metal, 32K real-text prompt,
                                             # ctx 65536, --arena-mb 22528 (live auto), cold arena, every bench
                                             # through tools/realrun_lock.sh; ~25-40 min
# options: --prompt 32768 --replay-prompt 8192 --reps 2 --arena-mb 22528 --variants base,v2,v3,...
#          -- <extra bench args>   (e.g. -- --io-threads 4)
```

The prompt file is `build/prefetch_vote_ab/real_prompt.txt`: README + `docs/reports/*.md` + `src/core/model.cpp`,
as in SYNTHESIS §2. Each bench is:

```
tools/realrun_lock.sh build/nemo bench --weights-dir W --backend metal --prompt-file real_prompt.txt \
  --prompt 32768 --tokens 8 --temp 0 --mtp off --ctx 65536 --arena-mb 22528 --no-arena-warm \
  --log-level info --log-file OUT/<v>.<rep>.jsonl --summary-file OUT/<v>.<rep>.json <variant flags>
```

| variant | flags | compares to |
|---|---|---|
| base | (defaults) | — |
| v2 / v3 | `--prefetch-vote 2` / `3` | base |
| v2b96 | `--prefetch-vote 2 --prefetch-top-b 96` | base |
| b64 | `--prefetch-top-b 64` | base |
| first | `--prefetch-first-moe on` | base |
| v2first | `--prefetch-vote 2 --prefetch-first-moe on` | base |
| auto_full / auto_kv | `--spec auto --mtp-append full` / `kv` | auto_kv vs auto_full |

**Signals to read:**

1. **`replay.txt`** (from the debug replay run) gives precision, recall and `kept/hits` vs the union for votes
   1/2/3/4/6/8 and top-B 32/64/96/128, separately for the lookahead layers and the first MoE layer. If the vote-2
   row loses more than ~10% of hits, expect v2 to lose.
2. **`summary.txt`** gives, per variant: prefill tok/s per rep, ratio to its reference, and prefill-phase
   misses, pf issued, pf wasted and GB read. It also checks that the first 8 generated ids equal base (greedy
   identity; a mismatch is a bug and blocks everything).
3. **Debug per-layer view** (optional): re-run one variant with `--log-level debug --prompt 8192`. Then
   `python3 -I tools/prefetch_vote_replay.py <log> --votes 1,2,3` shows the selection, and the `layer` events'
   `miss` per layer show whether the first MoE layer still dominates.

**Decision rules:**

- **Vote / top-B / first-MoE:** adopt a variant as the new CLI/serve default only if both reps' prefill tok/s
  are ≥ **1.08 × base**, ids are identical, and decode p50 is not worse by > 2%. If several pass, take the
  largest gain. Then confirm it once at 8K and once with `--spec auto`. Before any default flip, also check
  that the 22 GiB live-like box state holds (swap unchanged).
- **`--mtp-append kv`:** adopt if auto_kv ≥ 1.01 × auto_full with identical ids. Since the rows are bitwise
  identical, "not slower" (≥ 0.99) is enough to flip the default. That flip is the only one this branch
  would make without a measured gain.
- If **nothing passes** (vote rows ≤ base), the 33% waste is mostly vote-heavy mispredictions. Record that
  and move to the arena levers: P1-2 auto-max/elastic arena, P2-2 SLRU.

## 7. Risks

- **Prefill diversity / loss of prefetch coverage.** Real agentic/code text spreads routing. A threshold can
  drop useful single-vote prefetches and re-expose demand latency (the `--no-prefetch` regression, 177 → 141
  tok/s). This is mitigated by measuring first (replay) and by flags that default off.
- **Chunk tails / small forwards.** Forwards shorter than `prefetch_vote_min_n` (default 16) keep the union.
  This includes decode, spec verify (n ≤ 8) and the last chunk of a prompt when it is under 16 tokens. Spec
  auto still forces `prefetch_width 0` + demote on top of this (`engine_host.cpp:589-596`).
- **Bitwise / ordering.**
  - Logits do not depend on IO scheduling; this is tested on the CPU sync and Metal wave paths.
  - Prefetch ids stay ascending; top-B ties go to the lower id. Arena events stay deterministic for a given
    arena state.
  - The first-MoE prefetch adds one `Prefetch` event before the first MoE layer's fetch, only when the flag
    is on. `test_arena_pipelining` still asserts none with it off.
  - The new arrays are recorded only with `record_events` (debug); there is no per-token overhead at info
    level. The vote vector is 512 entries per lookahead per layer call, negligible.
- **`mtp_append` syncs.** Both `sync_all()` calls are kept on purpose:
  - The first is effectively free: the preceding `forward()` already ended with `sync_all()`, and the
    workspace is about to be rewritten.
  - The second is required: callers (`MtpSession::commit_draft`, `AutoSession`, the guard) read or truncate
    MTP rows on the host right after.
  - Dropping the second would let the next forward's host-side embedding overlap the MTP GPU work, for well
    under 1 ms/chunk. Not worth the ordering risk.
- **No config-file keys.** The GUI contract test (`gui/Tests/NemoKitTests/EngineArgsTests.swift`
  `testFlagOnlyKeysMatchTheServer`) forbids the server reading `model.advanced.*` keys the GUI does not write.
  The knobs are therefore CLI-only for now (they work with `nemo serve` too, as common flags). If the parent
  flips a default, change `Opts` in `engine_host.hpp`. Exposing a knob in config.json needs the GUI
  `Config.swift` + design doc §4 + `advancedConfigKeys` change in the same commit.

## 8. Refuted or corrected premises; open questions

**Refuted / corrected premises:**

- **"The first MoE layer has no lookahead, so its union is all misses (~1/28 of exposed misses recoverable by
  cross-chunk prefetch)."** It has no lookahead, but its routing becomes known right after its own router
  readback: the router is issued before the block's mixer, and the demand reads start while the mixer runs.
  Its misses are by construction non-resident experts, which the previous chunk's union (almost always still
  resident at 22 GiB) cannot predict (§5.2). Expected gain ≈ 0. The flag is kept, tested, default off.
- **"`mtp_append` runs the full `dsa_mixer` + 64× rmsnorm per half + 2× sync."** Confirmed. Now 2 strided
  norm ops + KV rows only, under `--mtp-append kv`. The 2 syncs stay (§7).
- **"top-B ∈ {16, 24, 32}" (cross-check P0-3, phrased as a read budget).** This implementation's B caps
  *targets* (candidates), deterministic by votes then id. At ~160–170 targets per layer per chunk, B ≤ 32 is
  close to no prefetch. A true read budget would need the arena to stop after B issued reads, in vote order.
  That is a possible follow-up if the replay shows votes rank useful targets well (open question 2).

**Open questions for the parent:**

1. **First-MoE predictor.** Would the first MoE layer's gate applied to the initial (embedding-only) streams
   at forward start predict its routing well enough to prefetch it? This can be measured offline by adding
   that prediction to `look_pred_` for layer 5 at debug level. Worth it only if layer 5 still holds ~30–40% of
   prefill misses in the steady state (the cold-start figures above are from a cold arena).
2. **Read budget vs target cap.** If replay precision rises steeply with votes, would an arena-side "≤ B
   issued reads per layer, highest votes first" (prefetch ids ordered by votes instead of id) beat the target
   cap? The FIFO order would also put the likeliest reads first.
3. **Demote under prefill.** The CLI default is demote on, and it is forced on under `--spec auto`. REPORT-arena
   §4.4 found demote raised decode reads 36–72%. Prefill with demote off is still untested. It is a one-flag
   A/B (there is no off switch today besides the library default; add `--demote-unused-prefetch off` if
   wanted).
4. **Does chunk 64 stay right with a threshold on?** Larger chunks give more votes per expert, so thresholds
   discriminate better. The parent measured chunk 128/256 worse with the union (156/76 vs 177 tok/s). With
   vote ≥ 2 the union growth that hurt them is filtered. The default stays 64 per instructions; a later
   `--chunk 128 --prefetch-vote 3` row is cheap to add via `--variants` + `-- --chunk 128`.
