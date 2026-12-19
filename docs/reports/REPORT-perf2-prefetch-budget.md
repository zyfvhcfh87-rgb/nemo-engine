# REPORT-perf2-prefetch-budget: config/GUI prefetch knobs, demote off switch, vote-ordered read budget

Branch `perf2-prefetch-budget` (base `main` 9de2161). Follow-up to `REPORT-perf-prefetch-mtp.md` §7–§8 (open questions 2
and 3) and prefill REPORT §4 lever 2b / E2.

**Status:** implemented and verified on synthetic models only. Every new behaviour is opt-in, and the defaults
are the old behaviour. Real-weight numbers are pending the parent run (§6).

**Hard gates followed on this branch:**

- No real weights were opened or run. No `nemo` / `serve` / `bench` / `chat` / `eval` / `vision` /
  `NemoEngine.app` ran on real weights.
- Nothing touched `~/nemo-engine/weights`, `~/Library/Application Support/NemoEngine`, `~/.cache/nemo-engine`,
  `~/Library/Logs/NemoEngine`, `.realrun.lockdir` or port 6366.
- Suites that start `build/nemo` ran on synthetic models with a throw-away `HOME` (under
  `~/.hermes/cache/scratch/nemo-perf2/impl/prefetch-budget/`), so the warm-start file never reached the real
  `~/.cache`.
- `tools/prefetch_budget_ab.sh` was run only on the synthetic CPU model, with `--no-lock`.
- Only this worktree was modified. The root `Makefile` is unchanged.

## 1. Summary

| lever | CLI / `model.advanced.*` / `EngineConfig` | default | outputs | expected real-text effect (unverified) |
|---|---|---|---|---|
| Vote-ordered read budget: pass the lookahead selection to the arena most votes first, and start at most B reads per MoE layer per prefill forward | `--prefetch-budget B` / `prefetch_budget` / `prefetch_budget` (0..512) | 0 = off | bitwise equal (tested CPU + Metal) | may remove a large share of the 1.43 GB/chunk wasted prefetch reads; sign unknown (§5) |
| Demote off switch | `--demote-unused-prefetch on\|off` / `demote_unused_prefetch` | on (server, CLI, GUI); library `false` unchanged | bitwise equal | prefill A/B of REPORT-perf-prefetch-mtp §8 Q3 |
| Config/GUI exposure of the existing knobs | `prefetch_vote`, `prefetch_vote_min_n`, `prefetch_top_b`, `prefetch_first_moe`, `mtp_append_kv_only` | 0 / 16 / 0 / false / false | unchanged | lets the parent flip a winner in config.json without a rebuild |

**Diagnostics.**

- New arena stat `prefetch_over_budget`: non-resident targets dropped because the call's budget was spent. It
  appears in the summary `arena` object and in the prefill `phase` event.
- At debug level, `moe` layer events carry `vote_res` / `vote_res_hit [16]`: candidates already resident or
  loading when the prefetch was issued, so they need no read.
- `tools/prefetch_vote_replay.py` now reports reads / useful / wasted reads / est. GB, and `--budget B` replays
  the read budget offline.
- `tools/prefetch_budget_ab.sh` is the parent-run real-weight A/B.

**Recommended defaults until the parent's A/B:** keep everything as it is (budget 0, demote on). §6 has the
decision rule.

### Brief premises: checked

- "Knobs not wired into config.json/GUI": correct.
- "`host` sets `cfg.demote_unused_prefetch`?" It did (`cfg.demote_unused_prefetch = o.demote_unused`), but three
  things were missing:
  - there was no off switch: the CLI flag only set it true;
  - there was no config key;
  - `--spec auto` force-set it true.
- "No arena-side budget ordered by votes": correct. `vote_select` returned ascending ids, and top-B capped
  *targets*, most of which are already resident.
- **Correction to the budget unit** (from §5.1 of the previous report and §4 here). Real text has ~160–170
  candidates per layer per 64-token chunk but only **~34 prefetch reads** per layer per chunk: (484 + 429)
  reads / 27 lookahead layers. So a target cap of 32 is close to `--no-prefetch`, while a read budget of 32 is
  close to no cap. The budget is therefore defined in issued **reads** (§2.1), not targets.

## 2. Design

### 2.1 Read budget (`prefetch_budget`)

The gate is `prefetch_budget_on(n)`: `prefetch_budget > 0 && n ≥ prefetch_vote_min_n`, the same size gate as the
vote filter. Decode (n = 1), spec verify (n ≤ 8) and short tail chunks are never budgeted.

**Selection.** The lookahead computes the same votes as before. The selection is then:

- with the vote / top-B filter on: `vote_select(votes, prefetch_vote, prefetch_top_b)`;
- otherwise: the union.

With the budget on, `router::vote_select_ranked` returns that same set ordered by **votes descending, ties to the
lower id**. It is deterministic and unit-tested against `vote_select` as a set.

**Arena.** The new overload `ExpertArena::prefetch(layer, ids, max_reads, &kept)` walks `ids` in the given order:

- A resident or in-flight target is touched (MRU, gen-stamped) exactly as before. It costs no budget.
- A target that needs a read is issued while `issued < max_reads`. Once the budget is spent, the remaining
  non-resident targets are dropped (`prefetch_over_budget`) without claiming a slot.
- Reads are submitted in walk order, so `ThreadedPreadReader`'s FIFO prefetch queue reads the most-voted experts
  first. `promote()` on demand is unchanged: it finds the queued job by destination.
- `pf_keys_[layer]` (demote bookkeeping) gets exactly the issued keys, as before.
- Slot claiming, pinning and eviction invariants are untouched. The walk uses the same `claim_locked`, and the
  same gen stamp keeps a call from evicting its own touches.

**Budget unit: reads issued per target MoE layer per forward.**

- `NemoModel::pf_budget_used_` is reset at the start of every `forward()`.
- With `prefetch_depth 2`, the N+2 lookahead (made at layer N) and the N+1 lookahead (made at layer N+1) into the
  same layer **share** its budget. The earlier, less accurate N+2 call spends first, and this is deterministic
  (tested: reads per (forward, layer) ≤ B).
- The first-MoE cross-chunk prefetch uses its layer's budget, since it is the only prefetch into that layer.

**Fewer candidates than B.** Nothing is added: only experts with ≥ 1 vote (≥ `prefetch_vote` with the filter)
are ever candidates.

**Diagnostics.**

- `look_pred_` (`pred` / `pred_hit`) is the kept set, i.e. the ids not dropped for budget, sorted for the
  binary search.
- The access trace records the kept ids in call order. Replaying them through plain `prefetch()` at the same
  capacity reproduces the call, because dropped ids were non-resident and never claimed a slot. This is tested.
- `EngineConfig::record_prefetch_calls` (tests only) logs each call: ids in order, their votes, budget left,
  reads issued, kept ids and the forward sequence number.

**Budget 0 is the old code path.** `prefetch_selected` calls the original `arena_->prefetch(layer, ids)` with
ascending ids. Test (b) checks the arena event log, every `ArenaStats` counter and the call list event for event
against the default config.

**Budget ≥ reads is not a no-op.** With a budget that never binds (e.g. 512), the reads are the same but in vote
order. That changes FIFO and LRU recency order, and so later misses (synthetic: 1166 vs 1332). The A/B therefore
has a `bud512` row for "vote order alone".

### 2.2 Demote

- `--demote-unused-prefetch` now takes `on|off` (default on), like `--prefetch-first-moe`. The GUI contract
  marks it value-taking.
- `effective_demote_unused(o)` decides, and the init event logs the effective value. `--spec auto` no longer
  force-sets it. The default is on, so every existing invocation keeps auto's behaviour, and only an explicit
  off (CLI or `demote_unused_prefetch: false`) changes it. This mirrors `effective_prefetch_width`, where an
  explicit flag wins under auto. It is tested in `test_serve prefetch_config` and in the diag CLI test (init
  event under `--spec auto`).
- **Breaking-change note:** the bare form `--demote-unused-prefetch` (no value) is now a usage error. No script,
  test or GUI path in the repo used it (`EngineArgs` never emitted it).

### 2.3 Config / GUI

Seven new `model.advanced` keys, emitted after `prefix_checkpoints` in this order:

`prefetch_vote` (0–512), `prefetch_vote_min_n` (1–65536), `prefetch_top_b` (0–512), `prefetch_budget` (0–512),
`prefetch_first_moe` (bool), `demote_unused_prefetch` (bool, **true**), `mtp_append_kv_only` (bool; false = `full`,
true = `kv`).

- They are all reload tier. Flags still win over the config file.
- The same order is used in `EngineArgs.advancedConfigKeys`, `Config.swift` (defaults, parse, emit), the
  Validation ranges, the Advanced view rows, the design §4 paragraph and `docs/serve-api.md`.
- `mtp_append_kv_only` is documented in §4 as `--mtp-append`. The GUI contract test's flag→key mapping gains
  that one special case, next to `--no-prefetch` → `prefetch`.
- The keys are not in `legacyFlagOnlyConfigKeys`, following the `prefix_*` precedent: a pre-P4 server does not
  know these flags at all.
- CLI validation now also bounds `--prefetch-vote` / `--prefetch-top-b` at 512 and `--prefetch-vote-min-n` at
  65536, to match the config ranges.

## 3. Changes

| file | change |
|---|---|
| `src/core/router.{hpp,cpp}` | `vote_select_ranked` (vote-desc, ties to lower id) |
| `src/core/arena.{hpp,cpp}` | `prefetch(layer, ids, max_reads, kept*)`; `ArenaStats::prefetch_over_budget`; `present()` (Ready or Loading) |
| `src/core/model.hpp` | `EngineConfig::prefetch_budget`, `record_prefetch_calls`; `PrefetchCall`; `prefetch_budget_on`; `MoeWaveInfo::vote_res/_hit`; `pf_budget_used_`, `look_res_` |
| `src/core/model.cpp` | `prefetch_selected()` (old ascending call, or the budgeted vote-ordered one) used by the lookahead lambda and the first-MoE prefetch; per-forward budget reset; residency diagnostics |
| `src/diag/tracer.cpp`, `log.hpp` | `vote_res`, `vote_res_hit` on moe layer events |
| `src/app/engine_host.{hpp,cpp}` | `Opts::prefetch_budget`; `--prefetch-budget`; `--demote-unused-prefetch on\|off`; ranges; `effective_demote_unused`; wiring; init `arena.prefetch_budget`; `arena_json` `prefetch_over_budget` |
| `src/server/config.cpp` | seven keys: parse + emit |
| `src/main.cpp` | usage text (`--prefetch-budget`; demote `on\|off`, "no off switch" drift fixed) |
| `gui/Sources/NemoKit/{EngineArgs,Config,Validation}.swift`, `NemoEngineApp/Views/Advanced.swift` | contract + UI |
| `docs/design-gui-app.md` §4, `docs/serve-api.md` | keys, flags, defaults |
| `tools/prefetch_vote_replay.py` | read columns, `--budget`, `--span-mb`; old CLI/JSON keys unchanged; old logs skip `--budget` |
| `tools/prefetch_budget_ab.sh` (new) | parent-run real-weight A/B (§6) |
| tests | below |

## 4. Tests (synthetic only) — results on the final tree

| command | result |
|---|---|
| `make test-router` | **39/39 tests, 13,289 checks, 0 failed** (new: `prefetch read budget: given order, <= B reads, resident free, trace`) |
| `make test-router-san` (TSan, then ASan + UBSan) | **39/39, 13,289 checks, 0 failed** (both) |
| `tests/run_orchestrator.sh opt` | **27/27 tests, 513 checks, 0 failed** (new: `vote-ordered prefetch read budget (prefetch_budget): IO only`) |
| `tests/run_orchestrator.sh san` | **27/27, 513 checks, 0 failed** |
| `tests/run_metal.sh opt` | **31/31 tests, 349 checks, 0 failed** (budget variants added to `test_metal_properties`, both models) |
| `tests/run_metal.sh san` | **31/31, 349 checks, 0 failed** |
| `tests/run_serve.sh opt` | `test_serve` **41 tests, 1,826 checks, 0 failed** (new `prefetch_config`); `test_serve.py` **26 tests, 445 checks, 0 failed** |
| `tests/run_serve.sh san` | `test_serve` **41 / 1,826 / 0**; `test_serve.py` **26 / 445 / 0** |
| `tests/run_diag.sh opt` | **15/15 tests, 690 checks, 0 failed** (new: `prefetch budget / demote on\|off: CLI + replay --budget`) |
| `tests/run_diag.sh san` (`--quick`) | **10/10, 325 checks, 0 failed** |
| `cd gui && swift test` | **132 tests, 0 failures**, 1 skipped (`testKeychainRoundTrip`, needs `NEMO_TEST_KEYCHAIN=1`, pre-existing). New: `testPrefetchSelectionKeysRoundTrip`, `testPrefetchSelectionRanges` |
| `make -f tests/diag.mk nemo -j6` | builds (compile only; never run on real weights) |
| `tools/prefetch_budget_ab.sh` on `build/diag/cpu` (`--backend cpu --no-lock --prompt 96 --replay-prompt 64 --ctx 512 --arena-mb 1 --tokens 4 --reps 2 -- --chunk 16 --prefetch-vote-min-n 8`) | runs end to end: replay table with `--budget` rows; warm-up + 15 variants × 2 reps interleaved; summary; ids identical everywhere. `--dry-run` and the missing-weights refusal (exit 2, nothing run, no out dir) were checked too |

### 4.1 What the new tests assert

- **Arena unit (`test_router_arena`)**, with a gated reader so IO timing is deterministic:
  - Budget 2 over `{7, 4r, 3, 2r, 9, 1}` (r = resident) gives reads `(5,7)` then `(5,3)` queued in that order;
    2 resident touches; 9 and 1 dropped (`over_budget` 2); kept `{7, 4, 3, 2}`.
  - Budget 0 still touches in-flight and resident targets.
  - A budget above the misses gives the plain prefetch.
  - An unknown expert is kept, skipped, and spends no read.
  - Demote still marks the unused budgeted read wasted and makes it the next victim.
  - The trace holds the kept ids in call order.
  - `max_reads = SIZE_MAX` is identical to the old call (counters + LRU order).
- **Orchestrator (CPU sync)**, 40-token prompt at chunk 16 (forwards of 16, 16, 8) + 6 decode steps, 40-slot
  arena:
  - (a) `vote_select_ranked` goldens; equal to `vote_select` as a set for 20 (vote, top-B) pairs.
  - (b) Explicit budget 0, and vote 2 with budget 0: arena events, all counters and the prefetch-call list are
    identical to the default; ids ascending.
  - (c) Eight variants: budget 3 / 8 / 512; 4 + vote 2; 5 + top-B 6; 3 + first-MoE; 4 + depth 2; 2 + vote 2 +
    top-B 8 + first-MoE + depth 2 + demote + 3 IO threads (min_n 8). For each:
    - logits bitwise == the union run;
    - every prefill-sized call is budgeted, votes strictly descending with ties to the lower id;
    - the set satisfies the threshold / top-B;
    - kept is an in-order subsequence of ids, and targets are dropped only once `issued == budget_left`;
    - reads per (forward, layer) ≤ B (depth 2 shares the budget);
    - `prefetch_over_budget` == the dropped targets;
    - small forwards keep the ascending unbudgeted call;
    - invariants clean, 0 exhausted, 0 IO errors.
- **Metal deferred wave path**, both test models: budget 2; budget 3 + async; budget 3 + vote 2 + top-B 6 +
  first-MoE + depth 2 + demote + async. In each, the greedy transcript `==`, last logits bitwise `==`, the order
  and budget checks above hold, and 0 pinned slots remain after the run.
- **`test_serve prefetch_config`:**
  - defaults (server demote **on**, library EngineConfig demote **off**);
  - emitted key order;
  - the GUI default doc keeps defaults;
  - full round trip (`config_json` → apply → same JSON);
  - 14 bad values rejected with nothing applied;
  - reload tier;
  - all flags, and flags > config file;
  - `--prefetch-budget` 0..512 bounds; bare / bad `--demote-unused-prefetch` rejected;
  - `effective_demote_unused` under `--spec auto` (default on, explicit off wins).
- **Diag CLI (`test_prefetch_budget_cli`):**
  - generated ids identical for base / budget 3 / budget 2 + vote + top-B + first-MoE + depth 2 + 3 IO threads +
    demote off, and for `--spec auto` vs auto + demote off + budget 4;
  - the init event carries `prefetch_budget` and the effective demote;
  - `prefetch_over_budget` is 0 at base and > 0 with budget 3;
  - `vote_res` ≤ `vote_all` and `vote_res_hit` ≤ `vote_hit`; histograms identical with a budget;
  - replay: union reads == Σ(cand − resident); budget 512 == union; reads ≤ B × calls and monotone in B;
  - a log stripped of `vote_res` skips `--budget` (rc 0);
  - bad flag values are rejected.

Synthetic output, illustration only (random router, 40-slot arena, ~15 candidates per layer). It says nothing
about real text:

```
budget 3       54 budgeted calls, 830 targets, 162 reads, 668 dropped; pf issued 1177 vs 1845, misses 1201 vs 1332
budget 8       54 budgeted calls, 830 targets, 432 reads, 398 dropped; pf issued 1447 vs 1845, misses  936 vs 1332
budget 512     54 budgeted calls, 830 targets, 830 reads,   0 dropped; pf issued 1845 vs 1845, misses 1166 vs 1332
budget 4+depth2 106 budgeted calls, 1629 targets, 216 reads, 1206 dropped; pf issued 1510 vs 1845, misses 1236 vs 1332
```

## 5. Expected real-weight effect (inferred; the A/B decides)

**Live per-chunk anatomy** (37K context, 22 GiB / 7,067 slots, 64-token chunk), from SYNTHESIS / the previous
report:

- 4.31 GB read per chunk: 377 demand reads (1.26 GB), 484 useful prefetch reads (1.62 GB), **429 wasted
  prefetch reads (1.43 GB, 33% of bytes, ≈ 100 ms raw IO)**;
- `prefetch_wasted / issued` ≈ 47%;
- that is ≈ 33.8 prefetch reads per lookahead layer per chunk (17.9 useful + 15.9 wasted), out of ~160–170
  targets.

**Budget scale.**

| budget | expected behaviour |
|---|---|
| B ≥ ~64 | rarely binds; ≈ vote order only (the `bud512` row isolates that) |
| B = 32 | trims the heaviest layers only |
| B = 16 | about halves prefetch reads |

**Best and worst case.**

- If votes ranked useful reads perfectly, B ≈ 18 would keep every useful read and drop every wasted one: −1.43
  GB/chunk (−33% bytes). That could be ~+30–50% prefill tok/s while SSD-bound, capped near the ~355 tok/s
  compute ceiling.
- Realistically, precision rises with votes but is not perfect. Example at B = 16 with ~75% of kept reads
  useful:
  - ≈ 432 prefetch reads, of which ~324 are useful;
  - ~160 useful reads become exposed demand misses (same bytes, now on the critical path);
  - wasted reads fall 429 → ~108.
- In that example, bytes fall ~25% (4.31 → ~3.2 GB/chunk) while exposed demand latency rises. The
  `--no-prefetch` result (177 → 141 tok/s: fewer bytes but slower) is the warning: **over-pruning loses**.
  Expected sweet spot: B ≈ 24–48. The grid brackets it with 16 / 32 / 64; add `bud24` / `bud48` through
  `--variants` if 16 and 32 straddle a peak.

**Why a read budget should beat top-B.** Top-B caps targets: resident ones lose their MRU touch, and B ≤ ~64
starves coverage. The budget spends only on reads, keeps every free touch, and issues the likeliest reads first
in the FIFO, so even a non-binding budget front-loads useful IO.

**Demote off under prefill.**

- REPORT-arena §4.4 found demote raised decode reads 36–72%.
- Under prefill, demote evicts mispredictions first. That is good if they stay wrong, bad if the next chunk
  routes them.
- No prior; it is one A/B row (`nodemote`).

**Read the replay first.** Before any SSD run, `replay.txt` from the debug pass gives per-budget reads, useful
reads and est. GB. If at the `--budget 16/32` rows `useful/union` stays ≥ ~90% while `reads/union` falls ≤ ~70%,
the A/B is promising. If useful falls in step with reads, expect ≤ 0.

## 6. Parent verification (real weights; one process at a time; quiet box)

Build `make -f tests/diag.mk nemo` on this branch. Then:

```bash
tools/prefetch_budget_ab.sh --dry-run        # plan: 1 debug replay + 1 warm-up + 15 variants x 2 reps, interleaved
tools/prefetch_budget_ab.sh                  # weights/ (else ~/nemo-engine/weights), metal, 32K real-text prompt,
                                             # ctx 65536, --arena-mb 22528, cold arena, all through realrun_lock.sh
# options: --prompt 32768 --replay-prompt 8192 --reps 2 --variants base,bud16,bud32,... --no-warmup
#          -- <extra bench args>   (e.g. -- --io-threads 4)
```

Each bench:

```
tools/realrun_lock.sh build/nemo bench --weights-dir W --backend metal --prompt-file real_prompt.txt --prompt 32768 \
  --tokens 8 --temp 0 --mtp off --ctx 65536 --arena-mb 22528 --no-arena-warm --log-level info \
  --log-file OUT/<v>.<rep>.jsonl --summary-file OUT/<v>.<rep>.json <variant flags>
```

| variant | flags | reference |
|---|---|---|
| base | (defaults) | — |
| v2 / v3 | `--prefetch-vote 2` / `3` | base |
| tb32 / tb64 | `--prefetch-top-b 32` / `64` | base |
| bud16 / bud32 / bud64 | `--prefetch-budget 16` / `32` / `64` | base |
| bud512 | `--prefetch-budget 512` (vote order only) | base |
| v2bud32 | `--prefetch-vote 2 --prefetch-budget 32` | base |
| nodemote | `--demote-unused-prefetch off` | base |
| auto / auto_kv | `--spec auto` / `--spec auto --mtp-append kv` | auto |
| c128 / c128v3 | `--chunk 128` / `--chunk 128 --prefetch-vote 3` | base (info) / c128 |

**Signals:**

1. **`replay.txt`**: per vote / top-B / budget, kept targets, precision and recall, plus `reads`, `useful`,
   `wasted-rd`, `reads/union`, `useful/union` and `est GB` (`--span-mb 3.33` = 1.43 GB / 429 reads).
2. **`summary.txt`**, per variant:
   - prefill tok/s per rep and the paired per-rep ratio to the same rep's reference;
   - prefill-phase misses, pf issued, pf wasted, **over-budget** and GB read;
   - first 8 ids == reference.
3. Optional per-layer view: re-run one budget variant at `--log-level debug --prompt 8192` and run
   `prefetch_vote_replay.py <log> --budget 16,32`. `pred` is the kept set; `miss` per layer shows where the
   exposed demand moved.

**Decision rules:**

- **Budget / vote / top-B / nodemote:** adopt as the serve default only if every rep's prefill tok/s ≥ **1.08 ×**
  the same rep's base, ids are identical, and decode p50 is not worse by > 2%. If several pass, take the largest
  gain. Confirm once at 8K and once with `--spec auto`.
- **How to adopt:** set the key in config.json (`model.advanced.prefetch_budget` etc.; reload tier, no rebuild),
  or change `Opts` in `engine_host.hpp` for the CLI default, plus the GUI default in `Config.swift` if it should
  ship.
- **`bud512` vs base** measures vote order alone. If it already passes, ordering is the lever and the budget is
  secondary.
- **`auto_kv`:** KEEP at ≥ 1.01 × auto; FLIP-OK at ≥ 0.99 (the rows are bitwise identical).
- **`c128v3` vs c128:** tells whether a threshold rescues chunk 128 (the previous report's §8 Q4). Compare
  c128v3 with base too before changing `model.chunk`.
- **"IDS DIFFER"** on any row is a bug and blocks everything.
- **If nothing passes,** the waste is mostly high-vote mispredictions. Record that and move on to the arena
  levers (auto-max/elastic arena, SLRU).

## 7. Risks

- **Over-pruning:** the `--no-prefetch` failure mode (exposed demand latency). Mitigations: default off, replay
  first, paired interleaved reps.
- **Vote order changes LRU recency even when the budget never binds** (`bud512`). This is IO only and logits
  are unchanged, but hit rates can move either way. The A/B row separates it.
- **Depth 2 shares one budget per layer,** and the less accurate N+2 lookahead spends first. If depth 2 + budget
  is ever adopted, consider per-depth budgets (not implemented; deterministic as is).
- **Residency in the replay is the base run's.** A budgeted run keeps fewer prefetched experts resident, so
  replayed reads are a first-order estimate; the A/B is the arbiter.
- **Debug-only cost:** with `record_events` (`--log-level debug`), each lookahead call queries
  `ExpertArena::present` for every candidate (≤ 512 short lock acquisitions per layer call). Info level and the
  default path pay nothing new. The budgeted path's `kept` vector is built only with debug or the test log.
- **CLI break:** the bare `--demote-unused-prefetch` (no value) is now a usage error (§2.2).
- **Bitwise:** unchanged by construction. Expert compute reads the same experts whether a span arrived by
  prefetch, demand or wave. A dropped prefetch only turns a later hit into a miss. No new pins or holds. Tested
  on CPU sync and Metal waves with async readers.

## 8. Open questions

1. **Per-depth budgets** for `prefetch_depth 2` (only if depth 2 is ever on).
2. **Adaptive B per layer:** e.g. B = max(16, 0.6 × the layer's union reads in the previous chunk). That only
   makes sense once the static grid shows a clear peak.
3. **A promote-aware order:** reads for layer N+1 queued behind N+2's in the FIFO. Today each call appends; a
   priority FIFO by (layer distance, votes) would let the nearer layer jump the queue. The reader currently has
   two priorities only (Demand / Prefetch).
4. **First-MoE predictor** (previous report, open question 1) is still open. The budget does not change it.
