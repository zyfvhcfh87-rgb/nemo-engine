# Adaptive speculative decoding (`--spec auto`)

Branch `adaptive-spec` on merged main `ecad0d8` (dense-int8 + spec-decode + warm-start).
Build: `make -f tests/diag.mk nemo`. Real-weight runs: `tools/realrun_lock.sh`, Metal, 64
generated tokens, prompt files as given (`--prompt` default 512: en 195 tokens, code 512,
rep 291). Box shared with other agents; medians below are interleaved locked runs, raw
values kept in scratch (`/tmp/final_bench2.txt`, `/tmp/rep_ab.txt`).

## Design

`--spec auto` is a new `--spec` value; defaults are unchanged (`--spec` still `off`,
`--mtp-depth` 1, `--sw-dense multi`). It drives a new `AutoSession` (`src/core/model.hpp/.cpp`)
that picks one of three paths per step and reuses the existing shared `SpecTarget`
(`verify` / `commit` / GDP rollback) for every drafted step:

1. **Prompt lookup** (when `lookup_draft` finds a match and the lookup gate is open):
   depth 1 initially, promoted to `--spec-depth` (default 6, tunable 1..8; MTP stays depth 1).
   A `--spec-depth N` on auto sets the max lookup depth.
2. **MTP depth 1** when no lookup draft is used and the MTP gate is open.
3. **Plain undrafted step** otherwise: `NemoModel::decode_step` + the plain `Sampler`
   (no full-probability round trip, so it is exactly plain decode).

**Rolling economics gates.** Each source keeps an EMA of recent success (accepted drafts per
drafted step; alpha 0.2 lookup, 0.35 MTP) plus observation count. Break-even is measured from
the step costs: a verified step costs ~30-52 ms vs ~19 ms plain, so MTP needs acceptance
~0.55-0.6 and lookup needs a healthy acceptance/length trade. An underperforming source is
put on a 64-step cooldown (`lookup_cd_until_` / `mtp_cd_until_`), then re-probed with reset
priors; this adapts across content changes (prose -> code -> repetitive list). Additional
signals, all recorded in the `mtp.auto` stats JSON:

- **Prompt structure score**: repeated 6-gram token coverage of the prompt. Repetitive text
  scores ~0.59 (code ~0.14, prose 0.00): >=0.25 starts lookup at full depth immediately, so a
  repetitive prompt drafts like `lookup d6` from step 1 instead of paying a ramp (short
  drafts would otherwise sample bonus tokens that break the repeated block). A flat prompt
  (<0.02) starts the MTP gate in cooldown for the first window, avoiding draft cost on plain
  prose.
- **Lookup weak-match skip**: on non-repetitive prompts a bare 2-gram / short match is only
  drafted when the matched suffix context is long (`back >= 12` tokens of identical preceding
  context = a genuinely repeated block/line) or lookup is already proven (EMA >= 0.72).
  Prose's accidental 2-grams and code's short repeats are skipped before verify; a long
  repeated block appearing mid-generation still triggers lookup, and a full accept with
  `back >= 7` promotes depth to the max.
- **MTP confidence guard**: an unproven first MTP probe whose draft distribution is nearly
  flat (`q_top < 0.30`) skips the verify forward (draft only, ~5 ms) and goes to cooldown;
  later the EMA acceptance gate uses `q_top` EMA (< 0.42) to avoid disabling MTP on a short
  reject streak when acceptance recovers (as on code).
- **MTP cache lockstep without cost**: MTP KV/indexer rows are needed for any future MTP
  step, but writing them on lookup/plain steps cost ~2 ms/step on repetitive text. Rows are
  queued in host memory (`pend_h_`, cap 512 rows) and flushed with one `mtp_append` just
  before the next MTP `propose`; invariants (`pos == L-1`, `mtp_len + queued == L-2`) are
  checked every step.

**Correctness.** Every drafted step is `SpecTarget::verify` -> `speculative_verify` (exact
speculative sampling, unchanged from the spec round); plain steps sample the target directly.
Greedy verification reduces to `argmax`, so greedy transcripts equal plain by construction;
sampled steps have the target conditional distribution on every path, so the output
distribution is unchanged. `tests/test_orchestrator.cpp` adds `test_auto` (greedy golden,
caches == fresh prefill, lookup promotion, MTP/plain transitions, sampled determinism).

## Per-prompt results (locked, medians of 3 interleaved runs, final build)

| prompt | config | tok/s (3 runs) | median | p50 ms | tok/step | acc | vs plain |
|---|---|---|---|---|---|---|---|
| en (195 tok) | plain | 51.77 / 51.78 / 52.58 | 51.78 | 18.96 | 1.00 | – | 1.00x |
| en | **auto** | 51.41 / 52.76 / 51.66 | **51.66** | 19.24 | 1.00 | – | **0.998x** (within -1%) |
| code (512) | plain | 49.54 / 52.02 / 51.92 | 51.92 | 18.94 | 1.00 | – | 1.00x |
| code | mtp d1 | 56.55 / 57.03 / 56.64 | 56.64 | 30.49 | 1.75 | 0.75 | 1.09x |
| code | **auto** | 56.59 / 56.99 / 51.13* | **56.59** | 30.72 | 1.75 | 0.75 | **1.09x** (= mtp d1) |
| rep (291) | lookup d6 | 117.41 / 113.51 / 118.24 | 117.41 | 50.44 | 6.00 | 0.833 | 1.00x |
| rep | **auto** | 113.27 / 118.55 / 111.64 | **113.27** | 52.56 | 6.00 | 0.833 | **0.965x (noise)** |

\* one code auto run hit an external load dip (p50 31.7 ms); its steps/tok-per-step/acc are
identical to mtp d1. Repetitive order bias: in an order-balanced set of 4 interleaved pairs
(8 runs, `/tmp/rep_ab.txt`) the medians are lookup d6 **112.7** vs auto **112.6** tok/s with
identical 11 steps, 6.00 tok/step and 0.833 acceptance; auto is the same lookup-d6 trajectory
from step 1. (State baseline lookup d6 was 118.9 tok/s; our runs here are 112-118 tok/s
depending on box load.)

What auto actually does on each prompt (from `mtp.auto`): en -> 63 plain steps, 0 verified
drafts (only lookup weak-match scans; flat prompt defers the MTP probe); code -> 36 MTP
steps, 0 lookup drafts, 27 accepts (matches mtp d1 exactly); rep -> 11 lookup d6 steps,
66 drafts, 55 accepts (matches lookup d6 exactly). Greedy auto: code 54.75 vs 50.35 plain,
rep 116.5 vs 56.5 plain; en 55.8 vs 56.2 plain.

## Greedy identity (final build, `--temp 0`, 64 token ids)

Plain vs `--spec auto`, comparing the prefill first token + all token-event ids:

| prompt | plain ids | auto ids | prefix identical | sha256 (first 64 ids, plain == auto) |
|---|---|---|---|---|
| en | 64 | 64 | yes | `58dee0057747a207` |
| code | 64 | 70 (last step overshoot) | yes | `b3e6e4f264d82653` |
| rep | 64 | 67 (last step overshoot) | yes | `9f5bf7f0a6256e02` |

Auto's final speculative step may emit extra tokens past the token budget; the first 64 ids
are byte-identical to plain on all three prompts. Verified also via `test_auto` on the
synthetic model (greedy transcript == golden, KV/indexer/GDP caches == fresh prefill).

## `--sw-dense` re-check (plain decode, warm, 2 runs each interleaved, en 64/64)

Warm snapshot: private `--arena-warm-file /tmp/adaptive_warm.bin`, one warmup run then
interleaved off/multi/all, off/multi/all (4 runs each; raw values in transcript):

| --sw-dense | tok/s (4 runs) | median | p50 ms |
|---|---|---|---|
| off | 62.92 / 61.42 / 63.07 / 61.27 | 62.17 | 15.82-16.30 |
| multi (default) | 62.91 / 62.95 / 62.08 / 61.54 | 62.49 | 15.87-16.27 |
| all | 62.80 / 62.87 / 61.39 / 61.45 | 62.13 | 15.87-16.29 |

All three within ~0.6% (noise); int8 dense weights already take the wide path at n = 1, so
the shuffle-wide n=1 path is neutral. **Default `--sw-dense multi` stays; no measured win.**

## Chat and suites

- Real `chat --spec auto` coherent (2 turns, `Say hello...` / `Explain why the sky is blue`,
  max 64 tokens): status ok, 15 MTP steps / 9 accepted, 39 plain steps, sensible reasoning
  text. A second 2-turn chat with 80-token budget also ok (44 MTP steps, 35 accepted).
- All suites green on final build:
  - `bash tests/run_metal.sh all`: 17/17 (176 checks)
  - `bash tests/run_orchestrator.sh`: 17/17 (261 checks; new `test_auto`)
  - `bash tests/run_diag.sh all`: 12/12 (573) + 7/7 (230)
  - `make test-router`: 29/29 (553)
  - `make -f tests/kvsam.mk test-kvsam`: 19/19 (18622)

## Gaps / notes

- MTP gate threshold is acceptance ~0.55 with a q-confidence guard; on a shorter-context
  prompt plain steps are faster, so real economics depend on context length (en 64-token
  variant: MTP needs ~0.8 acceptance). The flat-prompt deferral covers prose benchmarks but
  the first MTP probe on a structured-but-losing prompt still costs ~6 ms.
- Lookup strong-match threshold (`back >= 12`) and repetitive prompt score (0.25) are
  heuristics calibrated on the three prompt families; a code prompt with long repeated lines
  will draft lookup (adaptive depth shrinks/disables if acceptance falls, but one long probe
  can cost ~40 ms).
- Cooldown is 64 decode steps (task range 32-64), so adaptation after content changes takes
  up to one window (~1-2 s). Probe cost after cooldown is the draft cost.
- Deferred MTP rows are capped at 512; a flush mid-plain-run adds one batched append.
- Sampled equivalence is exact by the speculative-sampling construction (unchanged
  `speculative_verify`, tested in `kvsam`); no new large-sample real-weight statistical test
  was added for auto.
- Box throughput noise between paired runs is ±3-4% (order bias visible in the 3-run rep
  medians); the 8-run balanced rep pair confirms auto == lookup d6.
