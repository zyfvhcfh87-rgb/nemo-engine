# Speed lever B — speculative decoding that actually wins

Branch `spec-decode`. Base: `9670a48` (merged real-weight bench: 27.6 tok/s plain decode). All real-weight numbers
come from `tools/realrun_lock.sh` runs on the real `weights/` (read-only), Metal backend, `bench --tokens 128`,
3 rounds round-robin over configs, medians. Raw files: `build/spec_runs/final*/` (scratch, not committed).

**Bottom line**

* The ~44 ms MTP overhead was **not** in the draft or in commit/rollback. It was the **verify forward**. With n = 2–4
  tokens, the dense BF16/FP8 projections ran ~1.8x a decode step: the old kernels are load-instruction bound (2 B/1 B
  per lane) and the 8-wide predicated token tile pays for 8 tokens' accumulators at any n.
* Fix: new **shuffle-wide small-n dense kernels**. They are bitwise identical to the decode kernel, so greedy
  transcripts stay identical. The verify forward (n = 2) now costs **less than the old decode step** (31.8 vs 33.9 ms).
  Also: smaller grouped-expert tiles and a GPU-side GDP snapshot.
* With **default flags** (only `--spec` set, `--sw-dense` at its default `multi`, which only touches n ≥ 2):
  * MTP depth 1 beats plain by **1.47x** on realistic English prose (40.8 vs 27.7 tok/s) and **1.77x** on code.
  * Prompt lookup depth 6 beats plain by **3.06x** on repetitive text.
  * The ≥ 1.25x bar is met on the realistic English prompt (MTP d1). Medians of 3 locked runs.
* Honest caveat: part of that win is a kernel win that plain decode can have too (`--sw-dense all`, +35% plain,
  bitwise identical). Against that stronger baseline MTP d1 is 1.09x on prose and 1.32x on code, and lookup d6 is
  2.25x on repetitive text. §5 covers when spec wins and when it loses.
* Greedy (`--temp 0`) transcripts are **identical** to plain for every mode and prompt tried, in `bench` and in `chat`.

## 1. Where the 44 ms went (before; English prompt, 64 prompt / 64 generated tokens, `--mtp on`)

Per-forward breakdown from the debug JSONL (`tools/spec_profile.py`). Route = host waiting on GPU MoE work,
io = waiting for expert reads.

| forward | fwd p50 | moe (route / io / host) | readout | step p50 | tok/s |
|---|---|---|---|---|---|
| plain decode, n = 1 | 33.9 ms | 29.5 (25.8 / 3.0 / 0.6) | 4.0 | 34.3 | 28.34 |
| MTP d1 verify, n = 2 | 57.6 ms | 50.9 (44.3 / 5.3 / 0.9) | 6.2 | 65.4 | 23.46 |
| MTP d2 verify, n = 3 | 64.4 ms | 57.1 (47.7 / 7.4 / 1.5) | 6.7 | 78.0 | 28.22 |

MTP d2 step phases: draft 8.3–9.8 ms (two MTP-head forwards, ~4 ms each, of which 2.3 ms GPU with 1.5 ms of that
the int8 draft readout), **verify 67.2 ms**, commit 1.8 ms. Against a 34 ms plain step, the +44 ms is:

| item | ms / step | notes |
|---|---|---|
| verify forward − plain forward | **+30.5** | of which dense projections ~+20 (GPU), experts +3.7, expert IO wait +4.4, readout +2.7 |
| draft (2 MTP-head forwards) | +8–10 | ~4 ms each; 2.3 ms GPU, rest host/sync |
| snapshot + commit/rollback | +2–3 | GDP snapshot (host memcpy after a sync) + GDP replay on partial accept |

GPU kernel time per forward (kernel events): decode n = 1 **34.4 ms**, verify n = 2 **59.4 ms**. By kernel:

| kernel / context | n = 1 | n = 2 |
|---|---|---|
| matmul_bf16 / gdp | 14.0 | 24.6 |
| matmul_fp8 / moe (shared expert, router) | 5.0 | 9.3 |
| experts | 2.56 | 6.26 |
| matmul_bf16 / moe | 3.3 | 4.9 |
| matmul_fp8 / dsa | 2.0 | 4.0 |
| matmul_fp8 / dense | 2.0 | 3.8 |

So verifying 2 tokens nearly doubled the dense-projection cost: decode is memory-bound in principle, but these
kernels never reached memory bandwidth. Expert IO is the second-order term. Verify touches the union of experts of
all n tokens: ~190 MB of expert reads per d2 step vs 56 MB plain. Raising prefetch depth, IO threads or prefetch
width did not move it.

## 2. What changed

1. **Shuffle-wide small-n dense kernels** (`kernels/backend/backend_kernels.metal`: `bf16_rows_sw`,
   `fp8_rows_sw`; probe `tools/dense_sw_probe.mm`).
   * Each lane issues one wide load per 128-column block. `simd_shuffle` then hands lane l exactly the column it
     owned in `dense_matvec` (column 32k + l, from lane 8k + l/4).
   * The per-lane fma order and the final `simd_sum` are therefore unchanged, so results are bitwise identical to
     the decode kernel for every n.
   * R rows per simdgroup amortize the x loads; TB tokens per threadgroup (1/2/4) are compile-time, so no dead
     accumulators. FP8 decodes through half (exact; NaN code handled).
   * Measured: bf16 ~400–470 GB/s flat for n = 1..4 (old kernels 110–190); fp8 ~200–250 GB/s.
   * Dispatch (`backend_metal.mm matmul`): wide/i8 > sw > tiled > plain. sw applies for `sw_dense_min ≤ n ≤ 8`,
     BF16/FP8, aligned. New option `--sw-dense off|multi|all`: `multi` (default) = n ≥ 2 only, so plain decode is
     byte-for-byte the old path; `all` also takes n = 1.
   * The MTP draft head always uses sw at n = 1 (`SwDenseScope` in `mtp_forward`).
2. **Small-tile grouped experts** (`kernels/mxfp4/mxfp4_kernels.metal`).
   * The grouped MXFP4 kernel is now a template, instantiated at tile 8 (unchanged), 4 and 2. The host picks the
     smallest tile ≥ the largest group.
   * Verify unions are mostly 1–3 calls per expert, so this drops the dead accumulators. Experts at n = 3:
     8.73 → 7.24 ms GPU. Bitwise equal to the per-call kernel (tested for tiles 2/4/8).
3. **GPU GDP snapshot/restore** (`Backend::copy`, `vec_copy16`).
   * The verify snapshot of GDP state is now an in-stream GPU copy instead of sync + host memcpy. CPU backend:
     sync + memcpy.
4. **`SpecTarget`** (`model.hpp/.cpp`): the verify/commit half of spec decoding, factored out of `MtpSession`.
   * verify: snapshot → `forward_verify` → per-row sampler probs; n = 0 is a plain forward with no snapshot.
   * commit: truncate on full accept, GDP replay rollback otherwise.
   * `MtpSession` and the new `LookupSession` both use it, so lookup reuses exactly the same verify / accept /
     rollback.
5. **Prompt-lookup drafting** (`lookup_draft` in `mtp.cpp`, `LookupSession`).
   * Match the longest suffix n-gram (`--lookup-ngram` 3 down to `--lookup-min-ngram` 2) against the
     prompt + generated history, most recent earlier occurrence first. Draft the tokens that followed, up to depth.
   * q is one-hot, so `speculative_verify` accepts with probability p(d) (greedy: iff argmax). The output
     distribution is unchanged.
   * When there is no match, the step is a plain forward with no snapshot ("steps without a draft").
6. **CLI** (`main.cpp`): `--spec off|mtp|lookup` (unset = derived from `--mtp`, so defaults are unchanged:
   off), `--spec-depth N` (0 = mode default: mtp → `--mtp-depth`, lookup → 3; max 8, mtp ≤ 3),
   `--lookup-ngram`, `--lookup-min-ngram`, `--sw-dense`. Stats/JSON report mode, depth, empty steps and acceptance
   at each depth. Draft arrays are sized `kMaxDraft = 8`.

Defaults unchanged: MTP/spec stays off, plain decode uses the same kernels as before (`--sw-dense multi` does
not touch n = 1).

## 3. Correctness

* **Bitwise kernels** (`tests/test_metal_equiv.cpp`, "spec decode: shuffle-wide small-n dense kernels"):
  * 288/288 cases: sw vs the old kernels, bitwise, over C ∈ {128, 160, 260, 768} (block + tail paths),
    R ∈ {137, 64}, n = 1..9, bf16 + fp8 × 3 scale layouts.
  * All 256 e4m3 codes on both the block and tail paths.
  * `Backend::copy` deferred ordering + the unaligned fallback.
  * Grouped experts at tiles 2/4/8 == the per-call kernel, bitwise.
  * Mutation check: a wrong shuffle source lane makes 96/288 cases fail.
* **Orchestrator** (`tests/test_orchestrator.cpp`, "spec decode: prompt lookup drafting + shared verify target"):
  * `lookup_draft` unit cases.
  * Greedy `LookupSession` depth 8 on a repetitive prompt == the plain golden transcript, with drafts and
    rollbacks actually exercised, and the KV/GDP caches equal to a fresh prefill.
  * Sampled-mode determinism.
  * An oracle draft through `MtpSession`'s `SpecTarget`.
* **Real weights, greedy identity** (`--temp 0`, 64 tokens, token ids compared): English, code and repeat prompts ×
  {MTP d2, MTP d3, lookup d3, lookup d6} are all **IDENTICAL** to plain. Re-checked after the grouped-tile change:
  see §4.
* **Real `chat`**:
  * Greedy (`--temp 0`, "List three uses of copper and say why each matters."): the transcript is byte-identical
    for `--spec off`, `--spec mtp` and `--spec lookup`.
  * Sampled "Explain in two sentences why the sky is blue." is coherent with `--spec mtp` (2.67 tok/step) and
    `--spec lookup`.
* **Suites**: `tests/run_orchestrator.sh all`, `tests/run_metal.sh all`, `tests/run_diag.sh all`,
  `make -f tests/kvsam.mk test-kvsam` / `test-kvsam-san`, `make test-router`: all green.
  * `test_diag.py` learned the new `copy` kernel-event name.

## 4. Before / after (locked, medians of 3, `bench --tokens 128`)

Prompts (files in `tools/`):

* **en** — `tools/mtp_prompt_en.txt`, 64 tokens of realistic English prose:
  > The history of the printing press begins in the fifteenth century, when Johannes Gutenberg, a goldsmith from
  > Mainz, combined several existing technologies into a single system for mass-producing books. Before his
  > invention, most books in Europe were copied by hand, a slow and expensive process that kept literacy and
  > learning in the hands of a small elite. Gutenberg's press used movable metal type, oil-based ink, and a wooden
  > screw press adapted from those used to make wine. […] (full text in the file)
* **code** — `tools/spec_prompt_code.txt`, 512 tokens: a Python `Config` dataclass + `ConfigStore`
  (load/save/delete/validate) ending mid-way through `copy()`.
* **rep** — `tools/spec_prompt_repeat.txt`, 512 tokens: a release checklist with three identical five-item service
  blocks ("Build the container image and push it to the staging registry." …), ending at
  "Service: notification-service".

### Before (base `9670a48`, en)

| config | tok/s | vs plain | tok/step | acceptance | ms/step p50 | draft / verify / commit ms |
|---|---|---|---|---|---|---|
| plain | 28.32 | 1.00x | 1.00 | – | 34.7 | – |
| MTP d1 | 23.65 | 0.84x | 1.57 | 0.568 | 65.5 | 4.5 / 60.2 / 1.1 |
| MTP d2 | 23.73 | 0.84x | 1.84 | 0.421 | 75.9 | 8.3 / 67.2 / 1.8 |
| MTP d3 | 21.70 | 0.77x | 1.93 | 0.308 | 87.0 | 11.6 / 74.6 / 2.1 |

### After (this branch)

Final build, `build/spec_runs/final2/`. Two baselines: **plain** = default flags (`--sw-dense multi`, so n = 1 decode
runs the old kernels, same speed as base) and **plain+sw** = `--sw-dense all` (the new kernels also at n = 1).
Spec rows use default flags plus `--spec … --spec-depth …`.

| prompt | config | tok/s (3 runs) | median | vs plain | vs plain+sw | tok/step | acceptance | ms/step p50 | draft / verify / commit ms | steps w/o draft |
|---|---|---|---|---|---|---|---|---|---|---|
| en | plain | 27.77 / 27.69 / 27.54 | 27.69 | 1.00x | 0.74x | 1.00 | – | 35.5 | – | – |
| en | plain+sw | 37.37 / 37.36 / 37.15 | 37.36 | 1.35x | 1.00x | 1.00 | – | 26.3 | – | – |
| en | **MTP d1** | 41.06 / 40.77 / 40.77 | **40.77** | **1.47x** | 1.09x | 1.57 | 0.568 | 36.9 | 4.3 / 32.6 / 0.9 | 0 |
| en | MTP d2 | 36.29 / 36.75 / 37.02 | 36.75 | 1.33x | 0.98x | 1.84 | 0.421 | 47.2 | 8.2 / 40.6 / 1.6 | 0 |
| en | MTP d3 | 35.30 / 34.97 / 34.79 | 34.97 | 1.26x | 0.94x | 1.93 | 0.308 | 52.8 | 11.1 / 41.1 / 2.0 | 0 |
| en | lookup d3 | 27.17 / 27.04 / 27.04 | 27.04 | 0.98x | 0.72x | 1.00 | – (0 drafts) | 36.0 | 0 / 36.4 / 0.1 | 119 / 119 |
| en | MTP d1 + sw all | 41.02 / 40.83 / 40.21 | 40.83 | 1.47x | 1.09x | 1.57 | 0.568 | 37.0 | 4.3 / 32.8 / 0.7 | 0 |
| code | plain | 26.56 / 26.48 / 26.64 | 26.56 | 1.00x | 0.75x | 1.00 | – | 37.2 | – | – |
| code | plain+sw | 35.59 / 35.55 / 35.05 | 35.55 | 1.34x | 1.00x | 1.00 | – | 27.5 | – | – |
| code | **MTP d1** | 47.19 / 46.97 / 46.86 | **46.97** | **1.77x** | **1.32x** | 1.87 | 0.868 | 39.0 | 4.3 / 34.0 / 1.0 | 0 |
| code | MTP d2 | 42.42 / 42.28 / 42.36 | 42.36 | 1.59x | 1.19x | 2.15 | 0.575 | 50.0 | 8.1 / 40.8 / 1.5 | 0 |
| code | MTP d3 | 42.37 / 42.16 / 42.22 | 42.22 | 1.59x | 1.19x | 2.58 | 0.527 | 58.4 | 12.0 / 46.9 / 1.7 | 0 |
| code | lookup d3 | 30.63 / 30.50 / 30.27 | 30.50 | 1.15x | 0.86x | 1.22 | 0.219 | 38.2 | 0 / 39.0 / 0.5 | 69 |
| code | MTP d1 + sw all | 47.35 / 45.12 / 46.96 | 46.96 | 1.77x | 1.32x | 1.87 | 0.868 | 39.1 | 4.1 / 34.2 / 0.8 | 0 |
| rep | plain | 27.49 / 27.38 / 27.39 | 27.39 | 1.00x | 0.74x | 1.00 | – | 36.1 | – | – |
| rep | plain+sw | 37.29 / 37.11 / 37.10 | 37.11 | 1.35x | 1.00x | 1.00 | – | 26.4 | – | – |
| rep | MTP d2 | 60.77 / 61.20 / 61.19 | 61.19 | 2.23x | 1.65x | 2.80 | 0.902 | 44.4 | 8.2 / 36.6 / 1.1 | 0 |
| rep | MTP d3 | 65.91 / 66.27 / 66.86 | 66.27 | 2.42x | 1.79x | 3.61 | 0.870 | 52.7 | 12.3 / 40.9 / 1.3 | 0 |
| rep | lookup d3 | 78.25 / 78.07 / 78.59 | 78.25 | 2.86x | 2.11x | 3.17 | 0.784 | 39.5 | 0 / 39.7 / 0.5 | 3 |
| rep | **lookup d6** | 83.39 / 83.92 / 83.68 | **83.68** | **3.06x** | **2.25x** | 5.12 | 0.817 | 64.5 | 0 / 60.8 / 0.3 | 4 |
| rep | lookup d6 + sw all | 84.56 / 85.86 / 85.83 | 85.83 | 3.13x | 2.31x | 5.12 | 0.817 | 64.3 | 0 / 60.0 / 0.2 | 4 |

Sampled decode (default temperature), so acceptance comes from real draws. Base and this branch produce identical
acceptance statistics, i.e. identical transcripts, for the same seed. "steps w/o draft" for lookup = plain
forwards because no n-gram matched.

Per-forward view (English, 64/64, `tools/spec_profile.py`). The verify forward now costs about what a plain decode
step did:

| forward | before fwd p50 | after fwd p50 | after moe (route / io / host) |
|---|---|---|---|
| decode n = 1 (default `multi`) | 33.9 | 35.1 | 30.4 (26.9 / 2.7 / 0.6) |
| decode n = 1 (`--sw-dense all`) | – | 25.6 | 21.9 (17.9 / 3.0 / 0.6) |
| verify n = 2 (MTP d1) | 57.6 | **31.8** | 27.7 (21.0 / 5.7 / 0.9) |
| verify n = 3 (MTP d2) | 64.4 | **37.8** | 33.1 (24.1 / 7.6 / 1.3) |
| verify n = 4 (MTP d3) | – | 41.9 | 37.1 (25.9 / 9.9 / 1.3) |

GPU kernel time per forward with `--sw-dense all`: decode 24.7 ms, verify n = 2 29.0 ms, verify n = 3 31.5 ms (was
33.1 before the small-tile grouped experts). Dense projections are now flat in n. The remaining n-dependence is
experts (2.6 → 6.1 → 7.2 ms) plus expert IO wait.

**Greedy identity, final build** (`--temp 0`, 64 token ids):

* en: MTP d1, MTP d3 — IDENTICAL to plain.
* code: MTP d2 — IDENTICAL.
* rep: lookup d6 — IDENTICAL.
* Earlier build: en/code/rep × {MTP d2, d3, lookup d3, d6} — all IDENTICAL.

Greedy speeds from those runs: code MTP d3 55.8 tok/s, rep lookup d6 91.5 tok/s.

**Acceptance criterion:** with default flags + `--spec mtp --spec-depth 1`, realistic English prose runs at
**1.47x** plain (40.77 vs 27.69 tok/s, medians of 3, locked). Code: 1.77x. Lookup d6 on repetitive text: 3.06x.

## 5. When speculative decoding wins / loses

* **MTP depth 1 is the best MTP setting on realistic text.** Depth-1 acceptance is 0.57 on prose and 0.87 on
  code. Acceptance at depth 2/3 drops to ~0.42/0.31 on prose, while each extra depth costs ~4 ms of draft plus
  ~4–5 ms of verify (more experts, more IO). So d2/d3 lose to d1 on prose and code at 128 sampled tokens.
  * On highly predictable text (rep: 0.90 acceptance) d3 > d2.
  * **Recommendation to the parent: if MTP is enabled, default depth 1, not 3.** Today `--mtp-depth` defaults to 3,
    and the real `chat` run above used d3.
* **Against the stronger baseline** (`--sw-dense all` for plain): MTP d1 is +9% on prose and +32% on code.
  * Prose d2/d3 lose (0.98x/0.94x). The draft is now a big share of the step (4.3 ms of 37), and verify still
    pays 2x the expert IO.
  * Expected MTP gain ≈ tok/step ÷ (step / plain step) = 1.57 ÷ (36.9 / 26.3) ≈ 1.12. So MTP only clearly wins
    when acceptance ≳ 0.6.
* **Prompt lookup wins big on repetitive text and costs ~nothing otherwise.**
  * Repetitive checklist: d6 → 5.1 tok/step, 3.06x plain / 2.25x plain+sw. Long drafts pay off because matches
    are exact, and verify at n = 7 is only 60 ms thanks to the flat dense cost.
  * Prose: no n-gram ever matched (119/119 steps without a draft). Steps are plain forwards, about 2% slower than
    plain (36.0 vs 35.5 ms/step: the SpecTarget path computes full sampler probs instead of the fast sampler).
  * Code: 1.15x plain but 0.86x plain+sw. Matches are frequent but short and often wrong (acceptance 0.22).
* **Spec + `--sw-dense all`** equals spec alone (verify already uses sw at n ≥ 2, and the MTP draft always uses
  sw). The two levers don't stack beyond that.
* Where spec decoding can lose: long contexts where expert IO dominates (verify reads the n-token union), and
  sampled high-entropy text with low acceptance. The draft cost is then pure overhead: ~4 ms per MTP depth;
  ~0 for lookup without matches.

## 6. Gaps / next steps

* **Verify expert IO + expert reads.** Verify touches the union of all n tokens' experts. At n = 3, experts are
  still 7.2 ms GPU vs 2.6 at n = 1 (distinct weights, so inherent), and IO wait is 7–10 ms vs 3 ms. Prefetch knobs
  didn't help. Ideas: issue the draft tokens' routing early (the MTP draft knows its tokens one step ahead) so
  their experts are prefetched during the draft; bias the arena toward experts used by drafts.
* **Draft cost** (~4 ms per MTP-head forward, of which 1.5 ms is the int8 lm-head readout over the full vocab).
  A truncated draft vocabulary (FR-Spec style top-32k head) would roughly halve it. Depth > 1 MTP pays this per
  depth and, on prose, acceptance at depth 2/3 falls off (0.42/0.31 average), which is why d1 is the sweet spot.
* **Lazy p rows.** `SpecTarget::verify` computes sampler probabilities for all n + 1 rows. A greedy or early-reject
  path could stop at the first rejection.
* **Lookup on code** is weak (1.12x vs plain, 0.84x vs the stronger baseline). Code repeats identifiers rather than
  long spans. Lookup has no confidence gate, so a rejected long draft costs a full n + 1 verify. A length-adaptive
  depth (shrink after rejections) and a combined MTP + lookup draft (lookup when a match exists, MTP otherwise)
  are the natural next steps.
* **`--sw-dense all`** is a free +35% on plain decode, bitwise identical to the n = 1 kernel (the sw test runs
  at `sw_dense_min = 1`, n = 1..9, and greedy transcripts match). It was not made the default because of the
  "don't change defaults" constraint — the parent should flip it. That is the bigger, unconditional win of this
  round.
* **Fast sampler on no-draft steps.** Lookup steps without a match go through `SpecTarget`'s full-probability
  path; routing them through the plain sampler would remove the ~2% loss on prose.
