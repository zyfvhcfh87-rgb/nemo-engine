# REPORT — `--spec auto` polish (verify IO, adaptive MTP depth 2)

Branch `spec-polish` on base `d22b361`. Build `make -f tests/diag.mk nemo`; weights read-only.
All real-weight numbers: `tools/realrun_lock.sh`, Metal, worktree-local `--arena-warm-file
build/ab_snap.bin`. For the per-prompt tables the snapshot is made prompt-hot once (auto
warmup, save on), then frozen (`--arena-warm-save off`) for 3 round-robin rounds of
P (plain) / A (base d22b361 binary, built from `git archive` into `build/base-src`) / C
(this branch), medians reported. Defaults unchanged: `--spec` is still `off`.

## Changes

1. **Verify-chunk prefetch policy (auto only, pure IO scheduling).** `moe_finish`'s
   lookahead already unions **all n** chunk tokens (`select_experts_f32` loops t<n; debug
   `pred/l` = 25.9 at n=2 and 64.8 at n=7 ≈ n × width minus overlap; the only `nopred`
   layer is the first MoE layer, 1/forward). The problem was over-width prediction
   (`prefetch_width=16` → 26–65 predicted experts/layer vs 17–46 actually routed), and
   mispredicted prefetches staying MRU and evicting the hot union: prefetch reads
   (code 6243/run, rep 3288/run), evictions (7974 / 4140). `--spec auto` now sets the
   existing flags `prefetch_width=0` (top_k per token = the true union scale) and
   `demote_unused_prefetch=true`; the waves path's deferred union was not missing extra
   experts (same n-row `b.pl`), the churn was. Plain defaults untouched.
2. **`SpecTarget::verify` probs on worker threads** (main takes row 0; per-row
   `sampler_probs` is deterministic, bitwise identical output; saves ~0.5 ms at n=3,
   ~1.3 ms at n=7 on the host).
3. **MTP draft fast path:** reused draft scratch buffers and new `sampler_probs_ids` /
   `sample_from_probs_ids` (returns kept ids + `q_top` during the existing pass; the
   draft draw walks only kept ids) — removes four V=262k rescans per depth-2 step.
4. **Adaptive MTP depth 2 for code:** when `q_top >= 0.6` (`--mtp2-thresh`) draft the
   chained PostNorm second token and keep it when `q2_top >= 0.35` (`--mtp2-q2-thresh`);
   verify n=3. Gate EMA tracks d1-accepted so a rejected second token does not close the
   MTP gate. On code the sharp steps accept the 2nd draft at 0.75–0.82. `auto.mtp2_steps`
   is reported. 4-seed code average: base 59.1 → d2 61.8 tok/s (+4.5%; seed 3 ties).
5. **Diagnostics:** debug `moe` layer events carry `pred` / `pred_hit` (lookahead recall
   per layer, recorded only when `--log-level debug`); `AutoStats::mtp2_steps`.

## Verify-IO breakdown (debug profile, `tools/spec_profile.py`)

Same frozen snapshot per prompt; code before/after n=2 policy-only pair is also shown.

| prompt / config | fwd n | fwd p50 | moe (route / io / host) | readout | miss/fwd | union/layer | step p50 | tok/s |
|---|---|---|---|---|---|---|---|---|
| code plain | 1 | 17.1 | 14.2 (12.0 / 1.6 / 0.6) | 2.4 | 3 | 10.0 | 17.4 | 56.5 |
| code base auto | 2 | 22.6 | 19.5 (15.2 / 3.5 / 0.8) | 2.6 | 6 | 17.2 | 28.9 | 60.0 |
| code auto, policy only (d2 off) | 2 | 22.1 | 19.0 (15.4 / 2.8 / 0.7) | 2.6 | 4 | 17.2 | 27.7 | 60.7 |
| code final auto (4×n2 + 22×n3) | 3 | 26.6 | 23.1 (18.2 / 3.9 / 1.2) | 2.9 | 6 | 22.9 | 36.1 | 64.9 |
| rep base auto | 7 | 47.7 | 41.8 (31.0 / 9.4 / 1.7) | 5.3 | 16 | 46.2 | 51.2 | 117.0 |
| rep final auto | 7 | 40.7 | 34.7 (32.4 / 0.7 / 1.8) | 5.5 | 0 | 46.2 | 42.5 | 140.6 |

Lookahead (debug `pred`/`pred_hit`, predicted layers): width 16 base recall 73.8% (n=2) /
72.7% (n=7), precision 49.1% / 51.0%, pred/l 25.9 / 64.8; with top_k width: code 63–65%
recall, 67% precision, pred/l 16.6–22.2; rep 61.4% recall, 64.4% precision, pred/l 43.3.
Per-run prefetch reads / evictions: code 6243→3367 / 7974→4949 (n=2 pair), rep
3288→1450 / 4140→1450. Rep's warm union is now kept resident (0 misses/fwd, io 0.7 ms).
Per-token verify IO on code: 1.71 ms/token base n=2 → 1.67 ms/token final n=3 (d2 pays
for itself through tok/step, not through lower verify IO); policy alone cut n=2 IO 20%.

The same prefetch flags are not auto-magic: plain en with `--prefetch-width 0
--demote-unused-prefetch` also runs 65.9 vs 55.9 tok/s (p50 15.15 vs 17.59). We left the
plain defaults alone per the constraint; this is a free plain-decode lever for the parent.

## Per-prompt results (locked, frozen snapshot, medians of 3 interleaved rounds)

| prompt | config | tok/s (3 runs) | median | p50 ms | tok/step | acc | vs plain | vs base |
|---|---|---|---|---|---|---|---|---|
| en (195 tok) | plain | 56.8 / 55.5 / 55.6 | 55.6 | 17.21–17.70 | 1.00 | – | 1.00x | 1.005x |
| en | base auto | 55.3 / 55.1 / 55.9 | 55.3 | 17.56–17.79 | 1.00 | – | 0.995x | 1.00x |
| en | **auto** | 66.1 / 66.1 / 66.3 | **66.1** | 15.09–15.15 | 1.00 | – | **1.19x** | **1.20x** |
| code (512) | plain | 56.4 / 56.4 / 56.5 | 56.4 | 17.43–17.46 | 1.00 | – | 1.00x | 1.00x |
| code | base auto | 59.8 / 59.3 / 59.1 | 59.3 | 28.90–29.26 | 1.75 | 0.75 | 1.05x | 1.00x |
| code | **auto** | 65.1 / 64.1 / 63.9 | **64.1** | 35.45–35.85 | 2.33 | 0.72 | **1.14x** | **1.08x** |
| rep (291) | plain | 60.5 / 60.5 / 60.5 | 60.5 | 16.18–16.19 | 1.00 | – | 1.00x | 1.00x |
| rep | base auto | 117.6 / 117.3 / 117.5 | 117.5 | 50.82–51.01 | 6.00 | 0.833 | 1.94x | 1.00x |
| rep | **auto** | 141.0 / 141.2 / 141.0 | **141.0** | 42.33–42.41 | 6.00 | 0.833 | **2.33x** | **1.20x** |

Auto behaviour: en 63 plain steps (flat prompt defers MTP, as before; faster plain steps
come from the auto prefetch policy); code 27 MTP steps, 23 depth-2 drafts, 50 drafted /
36 accepted (d1 acc 0.778, d2 acc 0.750; 11/27 rollbacks, identically decoded prefix);
rep 11 lookup-d6 steps, 66 drafted / 55 accepted (same trajectory as lookup d6).

## Correctness, chat, suites

- Greedy identity (`--temp 0`, `--prompt 512 --tokens 64`, final binary, first token +
  token-event ids): en 64/64, code 64/65, rep 64/67; first 64 ids byte-identical to plain
  on all three prompts (prefix == true; auto may overshoot the budget on the last draft).
  Adaptive depth 2 partial accepts exercise GDP rollback in these runs.
- `tests/test_orchestrator.cpp` adds an adaptive-depth-2 auto case: greedy transcript ==
  golden, KV/indexer/GDP caches == fresh prefill (16 depth-2 drafts, all rejected, so
  rollback is exercised).
- Real `chat --spec auto` (2 turns, 64 tokens/turn, 128 generated): status ok, coherent
  reasoning text; flat prompt used 63 plain steps (MTP probe deferred, as designed).
- Suites green on final build:
  - `bash tests/run_metal.sh all`: 17/17 (176 checks)
  - `bash tests/run_orchestrator.sh`: 17/17 (263 checks)
  - `bash tests/run_diag.sh all`: opt 12/12 (573), san 7/7 (230)
  - `make test-router`: 29/29 (553)
  - `make -f tests/kvsam.mk test-kvsam`: 19/19 (18622)

## What didn't work (measured, removed)

- **Verify route memo** (per-layer expert picks keyed by last-4-token context, unioned
  into lookahead): raised recall code 73.8→76.9%, rep 72.7→85.2% (memo 42.8 ids/layer,
  71% precision on rep) but the extra prefetch ids brought no time: code io/layer stayed
  0.112 ms, rep 0.255 vs 0.268 ms, tok/s unchanged; removed.
- **Combined lookup+MTP draft** (when sampled MTP d1 == lookup l1, append lookup
  continuation tokens with one-hot q up to 2 or 4 extra): code tok/step 1.75→1.80/1.88
  but verify n=4 on 3 steps + extra draft/verify cost → 54.3 / 57.2 tok/s vs 59.4 base;
  lookup-only code remains weak (state baseline 1.15x plain). Rejected; lookup max depth
  stays 6.
- **Adaptive MTP depth 3** (`q2/q3 >= 0.55`, 20/28 steps): draft 9.8 ms, verify 30.5 ms,
  2.29 tok/step → 53.2 tok/s vs 59.1 base (depth-2/3 acceptance 0.86/0.89, still loses on
  cost). Full `--spec mtp --spec-depth 2` on code: 47.9 tok/s (step 39.4 ms) vs d1 59.1.
- **Higher prefetch width / deeper lookahead / more IO threads**: rep width 24 → io
  13.2 ms, miss 29/fwd, 108.6 tok/s; code width 32/48 → 46.8 / 9.1 tok/s (prefetch flood,
  20k/70k evictions); `--prefetch-depth 2` 59.4 / 59.2, `--io-threads 8` 58.9 — all
  neutral or worse vs top_k width.
- **Lookup depth 8 on rep**: 127.5 tok/s (8.12 tok/step, 8 steps, n=9 verify 63 ms)
  without the prefetch policy; with it d8 126.2 vs d6 130.7–141.0 → default max depth 6.

## Notes / gaps

- Auto-prose is now 19% faster than default plain because its plain steps inherit the
  auto prefetch policy; default plain decode is unchanged (recommend the parent flip
  `--prefetch-width 0 --demote-unused-prefetch` defaults after this round).
- Adaptive depth 2 thresholds were tuned on the code prompt family across 4 seeds
  (0.6/0.35); prose/repetitive never reach the gate (flat prompt defers MTP, rep uses
  lookup). `--mtp2-thresh 0` disables it.
- Sampled throughput still varies with trajectory (±2–4% across seeds); the greedy
  transcripts are the hard correctness check. Bench box noise between rounds ~1–2%.
