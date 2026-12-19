# REPORT: long-context validation and benchmark prep (issue #2)

Branch `longctx`. All evidence below is synthetic: kernels on KB–MB tensors, plus synthetic
mini-models under `build/`. No real weights were opened or run. The real-weight part is
`tools/longctx_bench.sh`, which the parent runs (§4).

## 0. Summary

- **No correctness bug in the sparse path**, from 2,048 to 131,072 keys:
  - indexer key append;
  - top-2048 selection across the boundary, including ties;
  - sparse MQA over fp8 K/V;
  - KV/indexer cache through chunked prefill and decode.

  Evidence:
  - CPU and Metal top-k equal an independent exact top-k on 429 kernel rows, 29 pipeline rows,
    5,168 in-forward rows (4,656 of them past the boundary), and 18 rows at 32K/128K keys, with
    0 near-ties needed.
  - Metal MQA is within 1.1e-4 of an fp64 reference.
  - A CPU mini-model with a prompt 16× its top-k is **bitwise** equal to the independent
    full-recompute `RefModel`, at chunk sizes 64 and 7.
  - Nothing under `kernels/dsa` or `src/core` needed a change.
- **Finding (numerics, not a bug).** Past the boundary, Metal and CPU forwards of the same model
  diverge 35× more than without selection: logits rel-L2 1.5e-3 vs 4.2e-5.
  - Cause: discrete rounding. 5% of query rows select differently (0.08% of keys), and 0.37% of
    fp8 K/V plane bytes encode differently, both from ~1e-7 arithmetic differences.
  - Proof: replaying the CPU's selections and K/V bytes inside the Metal forward brings the
    logits to **1.7e-7**.
  - Consequence: long-context Metal-vs-CPU equality can only be checked op by op or by replay,
    never on logits.
- **Finding (perf).** Decode sparse MQA costs ~0.8–1 ms per DSA layer per step once the context
  passes ~512 tokens. The backend runs one 128-thread threadgroup per query (`nsplit = 1`; the
  split-K merge kernel exists but is unused). That is **~6–8 ms of a ~40 ms decode step** at
  ≥ 2K context. It is the main long-context decode lever (§5).
- **idx_k int8.** The drift study (§3) finds the int8 perturbation is 0.26–0.48× the boundary
  churn the fp8 indexer already has by design, and it is unbiased. Skipping idx_k costs ≈ 10 µs
  per step and is bitwise identical below 2,049 tokens.
  **Recommendation: the server/GUI default `advanced.dense_skip = "router,idx_k"`, always.** The
  engine CLI default should follow if the parent's check says "skip idx_k".
- **Parent:** run `tools/longctx_bench.sh --weights-dir ~/nemo-engine/weights` (~25–30 min) and,
  separately, `... --smoke-1m` (§4).

## 1. What was added

| file | what |
|---|---|
| `tests/test_longctx.cpp` | 7 tests / 33 checks: kernel-level top-k boundary and ties, sparse MQA vs reference, DSA layer pipeline, Metal op timing, CPU and Metal mini-models past the top-k |
| `tests/longctx.mk`, `tests/run_longctx.sh` | opt (-O2) and san (ASan + UBSan) builds and runs; `run_longctx.sh [opt\|san\|all]`. Parent wiring at merge: `test-longctx: ; tests/run_longctx.sh` |
| `tests/orch_ref.hpp` | `RefModel` (the independent full-recompute reference) moved out of `tests/test_orchestrator.cpp` verbatim, so both tests share it; `test_orchestrator.cpp` now includes it (pure move, its suite still passes) |
| `tools/longctx_quant_study.cpp`, `docs/research/longctx-quant-study.md` | the idx_k int8 drift study (`make -f tests/longctx.mk quant-study`) |
| `tools/longctx_bench.sh` | the parent-run real-weight benchmark and checks |

The root `Makefile` is untouched.

## 2. Synthetic evidence

All numbers come from `tests/run_longctx.sh opt` on the M5 Max: 7/7 passed, 34 checks, 38 s,
max RSS 177 MB. The san run (`--quick`, which skips the timing test) passes 7/7 / 33 checks with
no ASan/UBSan report (31.5 s).

Shared fixture: 8,256 positions at the real DSA dims (indexer 4 × 128, top-k 2048, MQA
16 × 256, fp8 group 128). The synthetic keys have topic structure (12 topics, 192-token
segments), so the selection is non-trivial.

### 2.1 Cache appends
- Metal `dsa_kv_append` is bit-exact with the CPU encoder on all 8,256 positions.
- Metal `dsa_indexer_k_append` codes differ by one e4m3 step in 1 of 1,056,768 (an fp32
  LayerNorm rounding tie); the scales are identical.

### 2.2 Top-k across the boundary (deliverables a, c)
- **Shapes:** N ∈ {2048, 2049, 2050, 4096, 8192} keys × {1, 8, 64} query rows, plus a 64-row
  chunk straddling the boundary (p0 2016).
- **CPU:** 429/429 rows equal an independent exact top-k (`std::stable_sort`, lower position
  first on ties, output ascending); 186 of the rows are past the boundary.
- **Metal** (`dsa_topk`, 4-pass radix select): 429 exact, 0 near-tie, 0 wrong.
- **N = 2048:** all keys are taken. **N = 2049:** exactly one key is dropped (position 1574,
  score −0.46340), and it is the minimum score.

### 2.3 Ties (deliverable a, documented contract)
**The contract:**
- Query t sees keys 0..t.
- If t + 1 ≤ 2048, every key is selected, ascending, padded with −1.
- Otherwise the selection is the exact top-2048 by score, **ties broken toward the lower
  position**, written in ascending position order.
- −0 and +0 are equal scores: the CPU normalizes with `x + 0.0`, and Metal's radix key merges
  them.

**Tested at N = 4096**, with the expected set built from the rule itself:
- relu-zero ties (every head's dot ≤ 0) with positive head weights;
- the same with one negative head weight, which produces −0 scores;
- duplicate keys straddling the 2,048th slot.

Result: CPU == rule, Metal == rule, and CPU == Metal on every row.

**Not tested:** NaN scores. They need non-finite inputs. The CPU orders NaN first; Metal's
order is unspecified.

### 2.4 Sparse MQA (deliverable b)
- **Setup:** 292 query rows at N ∈ {2048, 2049, 4096, 8192} with the real top-2048
  selections. The reference is fp64 softmax attention over the selected rows, decoded with the
  engine's fp8 K/V semantics (e4m3 codes × pow2 scale per 128-group).
- **Results:** CPU max rel 6.0e-8. Metal (the MMA kernel, run in place on registered planes)
  max rel 1.1e-4, against a tolerance of 5e-4.
- **The selection matters:** at N = 8192, the top-2048 output differs from dense attention by
  rel-L2 0.59.
- **Negative control:** swapping out the single top key moves the reference by 6.4. The check
  can fail.

### 2.5 DSA layer pipeline
This runs `KVCache` + `IndexerCache` through chunked prefill to 8,192 tokens plus 4 decode
steps, with the same op sequence as `dsa_mixer`.

| | chunks | sampled rows | top-k | MQA rel | time |
|---|---|---|---|---|---|
| CPU | 48-token | 11 (9 past the boundary) | exact | 5.9e-8 | 742 ms |
| Metal | 512-token, every row selects and attends | 18 (13 past) | exact | 1.0e-4 | 693 ms |

The Metal cache planes match the CPU encoders: KV bit-exact, indexer within one e4m3 step.
Reserved: KV 4.4 MB + indexer 1.11 MB at 8,192 tokens.

### 2.6 Model level (end to end, past the top-k)

**CPU mini-model** (orchestrator dims, top-k 16):
- 256-token prompt (16× the top-k) + 4 greedy decode steps. All 5 logit vectors are **bitwise**
  equal to `RefModel`'s full recompute, at chunk sizes 64 and 7.
- Control with the same weights and top-k 4096 (no selection): the 12-token prompt gives
  identical logits; the 256-token prompt gives logits 1.24 rel-L2 apart. Selection is in effect.
- Prefill 183 ms. KV 0.79 MB + indexer 0.26 MB reserved.

**Metal mini-model** (real per-head dims, top-k 64):
- 640-token prompt (10× the top-k) + 6 steps, teacher-forced on the CPU transcript.

| check | result |
|---|---|
| Metal vs CPU logits | rel-L2 1.48e-3, argmax 7/7, all finite |
| same weights, top-k 2048 (no selection at 646 tokens) | rel-L2 4.22e-5 → 35× more drift with selection |
| in-forward witness (Metal for every op; each top-k row also checked against the exact top-k on Metal's own inputs; each MQA call also run on CPU) | 128 calls / 5,168 rows (4,656 past the boundary): **all exact**; MQA max rel 3.7e-5 |
| CPU-forward vs Metal-forward selections (transparent taps, bitwise checked) | 260 of 5,168 rows differ, 278 of 330,752 keys |
| fp8 K/V plane bytes, CPU forward vs Metal forward | 10,101 of 2,728,704 differ (0.37%) |
| Metal with the CPU's selections replayed | rel-L2 4.70e-4 |
| … plus the CPU's K/V plane bytes replayed | **1.71e-7** |
| Metal chunk 40 vs chunk 64 | bitwise identical |
| time | CPU prefill 3.8 s; Metal prefill 102 ms, decode 4.3 ms/step; KV 2.88 MB + indexer 0.92 MB |

**Reading.** Each kernel is exact or near-exact on its own inputs. The cross-backend logit
drift is entirely discrete rounding: tiny arithmetic differences flip fp8 codes or pow2 scales,
and swap near-tie keys at the 64th slot. Attention over a small selected set weighs each flip
heavily. This is the same mechanism the drift study measures for idx_k int8 (§3).

The test asserts:
- the replayed drift is ≤ 3× the no-selection control;
- the drift with its own selections is < 1e-2;
- argmax agrees on every readout.

### 2.7 Metal DSA op timing

These are informational: synchronous single ops, including ~150–200 µs of submit + wait. Each
figure is the median of 5 runs, in µs.

| keys | top-k n=1 | top-k n=64 | MQA n=1 | MQA n=64 |
|---|---|---|---|---|
| 64 | 185 | 267 | 305 | 356 |
| 512 | 184 | 278 | 1,116 | 1,200 |
| 2,049 | 168 | 210 | 1,744 | 1,149 |
| 8,192 | 169 | 302 | 1,043 | 1,016 |
| 32,768 | 195 | 653 | – | – |
| 131,072 | 327 | 3,346 | – | – |

- Earlier runs agree within ~10%, except MQA n=1 at 2,049 keys, which ranged 1.0–1.7 ms.
- MQA cost is bounded by the selected count (≤ 2,048), not by the context length. The MQA
  columns stop at 8,192 keys because the fixture holds 8,256 positions.
- The selections timed at 32,768 and 131,072 keys were also checked against the fp64 exact
  top-2048 (rows 0, 9, …, 63 of each call): 18/18 exact.

## 3. idx_k drift study (deliverable 2)

Full report: `docs/research/longctx-quant-study.md`. Tool: `tools/longctx_quant_study.cpp`
(~15 s).

**Setup.**
- The engine's quantizer (`quantize_i8_rows`, group 128) and the engine's own indexer and MQA
  code run on synthetic statistics.
- There are two scenarios: isotropic, and one calibrated to the real idx_k error (weight rel-L2
  6.81e-3 / output 2.31e-3, against the real 6.99e-3 / 2.23e-3).
- N runs over 2K, 4K, 8K, 32K and 128K keys.

**Results.**
- **≤ 2,048 keys:** no effect. The scores move (2e-2 / 3e-3), but the selection is identical.
- **Displaced top-2048 keys per query, int8 vs bf16 idx_k:**
  - iso: 13 at 4K, 17 at 8K, 33 at 32K, 45 at 128K (0.7–2.2%);
  - matched: 57 / 101 / 156 / 233 (2.8–11%).

  Every row past the boundary is affected.
- **Against the fp8 floor** (the same against an exact fp32 indexer): 28 / 35 / 73 / 107 (iso)
  and 205 / 381 / 567 / 825 (matched). int8 is 0.42–0.48× (iso) and 0.26–0.28× (matched) of it.
- **Unbiased:** the overlap with the exact selection is unchanged by int8 (±0.003), even under a
  4× amplified error.
- **Attention** (aligned regime, as DSA trains it): the displaced keys carry 0.02–5% of the
  mass, and the DSA output moves 0.41–0.70× as much as under the fp8 deviation.

**Recommendation.** The server/GUI should default to `--dense-skip router,idx_k`, **always**. A
ctx threshold buys nothing: both settings are bitwise identical below 2,049 tokens, and the cost
is +3.6 MB and ~10 µs per decode step. This mirrors the router decision. The engine CLI default
should change too if the parent's check (§4) says "skip idx_k".

## 4. What the parent must run (real weights)

Prerequisites:
- `build/nemo` built: `make -f tests/diag.mk nemo`, or the usual build.
- The memory freed, as for any real run. Every command goes through `tools/realrun_lock.sh`.
- The snapshot is worktree-local: `build/lc_snap.bin`.

```bash
# 0. what will run (no weights needed)
tools/longctx_bench.sh --dry-run --weights-dir ~/nemo-engine/weights
# 1. perf 4K/8K/32K/128K + idx_k check (1K control, 4K/8K/32K) + needle 8K/32K   (~25–30 min)
tools/longctx_bench.sh --weights-dir ~/nemo-engine/weights
# 2. 1M-context smoke (8-token prompt, 8 tokens), separately
tools/longctx_bench.sh --weights-dir ~/nemo-engine/weights --no-perf --no-check --no-needle --smoke-1m
```

Results go to `build/longctx_bench/results.md` (Markdown tables). The raw summaries are
`perf_<L>.json`, `idxk_*_<L>.json` and `needle_*.json`, and the JSONL logs are `perf_<L>.jsonl`.
The prompt is deterministic synthetic English (`prompt_text.txt`, MINSTD LCG, seed 20261218),
cut to `--prompt` tokens by the engine. Every perf run uses
`--ctx = prompt + tokens + 64` and `--arena-warm-file build/lc_snap.bin`.

**Expected signals.** These are estimates from §2.7 and the known ~340 tok/s prefill and
~40 ms decode at short context.

| section | expect | investigate if |
|---|---|---|
| perf: `prompt` column | = requested (4096 … 131072) | smaller (the script warns) |
| perf: prefill tok/s | ≈ 300–340 at 4K, ≈ 280–320 at 128K (DSA adds ~45 s to ~400 s: top-k ~28 s + MQA ~16 s) → **128K prompt ≈ 6.5–7.5 min** | < 250 tok/s, or a super-linear drop 32K → 128K |
| perf: decode step p50 | ≈ +5–8 ms over the short-context ~40 ms from 4K on (8 × ~0.8–1 ms MQA over 2,048 keys); then nearly flat to 128K (+~1 ms of indexer) | growing with ctx beyond ~+3 ms from 4K to 128K |
| perf: KV+indexer reserved | ctx × (kv + indexer bytes/token from the init event) ≈ 4 KB/token → ~0.54 GB at 128K | ≠ that |
| perf: peak RSS / footprint | short-run RSS + KV in use + ≤ 0.3 GB staging at 128K | ≫ that |
| perf: arena misses / GB read | per generated token similar to short-context runs (long context does not change routing locality much) | per-token misses ≫ short context |
| check: control 1024 | `rel-L2 max 0`, argmax 64/64: **bitwise** (the indexer selects every key) | anything else → the harness compares more than idx_k |
| check: 4K / 8K / 32K | small drift; verdict per §4.1 | — |
| needle 8K / 32K | `4729 retrieved: yes`; hash chunk 64 == chunk 48 | not retrieved at 8K (selection or prefill problem); hashes differ (chunk invariance broken on real weights) |
| 1M smoke | status ok, planned ≈ 45 GB (as before), KV+indexer reserved ≈ 4.3 GB, RSS near the short-run RSS (the reserve is lazy) | errors or clamped arena warnings |

### 4.1 Decision rule for `--dense-skip idx_k`

The script applies this rule and prints the decision.

1. **The control must be bitwise:** rel-L2 max = 0 and argmax agreeing on every readout.
   Otherwise the comparison is broken; stop.
2. **For each length ≥ 4K:**
   - **int8 ok** if argmax disagreements ≤ max(1, readouts/64) **and** TV mean ≤ 3e-3. The TV
     limit is the router precedent: quantizing the MoE router added +3.2e-3 TV, and it was kept
     BF16.
   - Otherwise **skip idx_k**.
3. **Any "skip idx_k"** → make `router,idx_k` the engine CLI default (`dense_quant_skip`) as well
   as the server/GUI default.
4. **All "int8 ok"** → keep the CLI default. The server/GUI default `router,idx_k` still stands:
   it costs nothing and removes a long-context unknown.

## 5. Perf expectations and levers (not changed in this round)

**Decode MQA: the biggest long-context lever.**
- **Cost now:** `dsa_sparse_mqa` runs `dsa_sparse_mqa_mma` with nsplit = 1, one 128-thread
  threadgroup per query. At decode, n = 1, so one GPU core walks all 2,048 selected keys for 16
  heads: ~0.8 ms of GPU time per layer, ~6–7 ms per step over 8 layers.
- **Fix:** split-K across threadgroups, plus the existing `dsa_mqa_merge` kernel (in
  `dsa_kernels.metal`, not loaded by the backend). This could take it to ~0.1–0.2 ms per layer,
  about **−5 ms/step (~12%) at ≥ 2K context**.
- **Constraint:** nsplit must depend on the selected-key count only, never on n, to keep the
  bitwise chunk invariance the tests rely on.
- **Done in REPORT-mqa.md** (branch `mqa`): split-K + merge wired, decode 706 → 56 µs per layer
  (synthetic); the real-weight A/B is pending.

**Indexer top-k.**
- Per 64-token prefill chunk, the cost grows linearly with context: 0.3 ms at 8K, 0.6 ms at 32K,
  3.2 ms at 128K, per layer.
- Over a 128K prompt that is ~28 s of ~7 min, so not a priority.
- Decode (n = 1) costs 0.17–0.32 ms per layer.
- **Done in REPORT-perf-dsa-indexer.md** (branch `perf-dsa-indexer`), bitwise.
  - Decode / verify calls of ≤ 16 rows at ≥ 16K keys run a multi-threadgroup exact top-k:
    synthetic 128K decode scores + top-k 170 → 54 µs per layer.
  - Prefill chunks score on simdgroup matrices: 64-row chunk at 128K 1.9 → 1.15 ms per layer.
  - The 64-row prefill top-k itself is unchanged.

**Staging scratch** (the memory note).
- **Pre-round:** each `dsa_indexer_topk` call staged `chunk × keys × 4 B` of scores. In deferred
  mode all 8 layers' scratch lived until the chunk's command buffer completed: ~0.27 GB at 128K
  context, ~2.1 GB per chunk for a **1M-token prompt**. The staging buffer grows by doubling and
  keeps retired buffers until completion.
- **Fixed in REPORT-perf-dsa-indexer.md §4.**
  - The scores now live in one private buffer reused by every call and layer, sized to one call
    (33.6 MB at 128K × 64 rows) and capped at 64 MiB per pass. A 1M context runs 4 bitwise row
    passes.
  - Measured in a deferred 8-layer test: staging peak 0.0 MB.
  - `Backend::scratch_stats()` reports the private buffers and the staging peak.

## 6. Gaps

- **No real-weight run** (by rule). The real score distribution at the 2,048th key, which sets
  idx_k's actual effect, is only bracketed by the synthetic scenarios. §4 closes this.
- **Tie handling:** NaN scores are untested (they need non-finite inputs).
- **Model size:** the Metal mini-model reaches 640 tokens with top-k 64 (10× the top-k). A
  real-dims top-k 2048 model forward at > 2K tokens ran only at layer level (§2.5, 8,192
  tokens), not through the full model.
- **Coverage above 8,256 keys:** the MQA and pipeline tests stop there. Above that, top-k
  exactness is checked on 18 timed rows at 32K/128K vs the CPU. Since perf-dsa-indexer, §5b also
  checks 42 shapes from 2,049 to 131,072 keys × 1–64 rows: every Metal indexer route against the
  pre-round kernels, bitwise.
- **1M-token prompts:** never run. The 1M smoke covers allocation and decode only. The indexer
  staging growth in §5 is fixed (REPORT-perf-dsa-indexer.md §4); a real 1M prompt is still unrun.

## 7. Regression runs

Run on 2026-12-18, sequentially, on this branch. Logs are in `build/regr/`. No ASan, UBSan or
TSan report appeared in any log.

| suite | result |
|---|---|
| `bash tests/run_diag.sh all` | opt 13/13 tests, 647 checks; san 8/8, 282 checks |
| `bash tests/run_metal.sh all` | opt 25/25, 261 checks; san 25/25, 261 checks |
| `bash tests/run_orchestrator.sh` | opt 21/21, 324 checks; san 21/21, 324 checks (validates the `RefModel` move into `tests/orch_ref.hpp`) |
| `make test-router` | 29/29, 553 checks |
| `make -f tests/kvsam.mk test-kvsam test-kvsam-san` | 19/19, 18,628 checks, both |
| `bash tests/run_longctx.sh all` | opt 7/7, 34 checks (37 s, max RSS 181 MB); san `--quick` 7/7, 33 checks (29 s) |

`tools/longctx_bench.sh` was checked in two ways:
- `--dry-run` against a non-existent weights dir: it prints every command and runs nothing.
- End to end on `build/diag_synth cpu` weights with `--backend cpu --no-lock`, at small lengths
  (`--lengths "128 300" --control-len 3 --check-tokens 2 --check-lengths 64 --topk 6
  --needle-lengths 200 --smoke-1m`). Every section produced its table:
  - the control was bitwise identical, and the check length drifted ("skip idx_k" on the random
    model);
  - the needle hashes matched across chunk 64 and 48;
  - the 1M smoke completed: ok, 2.52 GB KV + indexer reserved, RSS 0.15 GB.

  Without weights the script refuses (exit 2).

## 8. Parent real-weight run (2026-12-18, Metal, this Mac) — `tools/longctx_bench.sh --weights-dir ~/nemo-engine/weights`

Full tables: `build/longctx_bench/results.md`. Headlines:

| prompt | prefill ms (tok/s) | decode tok/s (step p50) | KV+indexer reserved | footprint | verdict |
|---|---|---|---|---|---|
| 4096 | 11521 (355.5) | 48.89 (20.2 ms) | 0.02 GB | 31.2 GB | ok |
| 8192 | 22554 (363.2) | 48.89 (20.4 ms) | 0.04 GB | 31.2 GB | ok |
| 32768 | 88841 (368.8) | 48.45 (20.6 ms) | 0.17 GB | 31.3 GB | ok |
| 131072 | 365497 (358.6) | 45.24 (22.0 ms) | 0.69 GB | 31.5 GB | ok |

- Prefill ~360 tok/s linear to 128K (6.1 min); memory accounting matches (footprint flat ~31.2–31.5 GB, arena not clamped).
- **Long-context decode costs ~+7 ms/step** (20.2–22.0 ms vs 13.2 ms short-context p50): the predicted 8 × ~0.8 ms sparse-MQA cost at `nsplit=1`. Flat 4K→128K. Next lever: enable/split the existing MQA split-K merge kernel (not changed in this round).
- **idx_k check:** control 1K bitwise; 4K/8K/32K argmax 63/64, 63/64, 64/64; TV mean 1.79e-3, 2.81e-3, 2.45e-3 (all < 3e-3) → **decision: keep idx_k int8 as the engine CLI default.** Server/GUI `advanced.dense_skip = "router,idx_k"` still recommended (costs ~10 µs/step, bitwise below 2049 tokens).
- **Needle retrieval:** 8K and 32K both retrieve `4729` (greedy, temp 0). The script's 24-token cap cut the 32K reply mid-`[THINK]` and scored "no"; re-run with `--max-tokens 96` answers `4729` (chunk-invariant hash for chunk 64 == chunk 48 at both lengths). Suggestion: bump the needle max_tokens in the script to ≥ 64.
- 1M smoke: not run in this pass (already verified earlier: `--ctx 1048576` allocates and runs; planned 45.0 GB).
