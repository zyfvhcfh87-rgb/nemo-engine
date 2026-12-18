# idx_k int8 at long context: indexer drift study (issue #2)

**Question.** Under the default `--dense int8`, the dense class `idx_k` is quantized at load to
int8 with one f32 scale per (row, 128 columns) (`ref::quantize_i8_rows`). `idx_k` is the DSA
indexer key projection `wk` [128, 3072] plus the head weights `weights_proj` [4, 3072], in
9 layers: 18 tensors, 3.6 M params.

Below 2,049 keys the indexer selects every key, so `idx_k` cannot change any output. That is
why REPORT-dense-quant.md measured it as "identical to the noise floor", and why it left long
context as a gap. Past 2,048 keys, the question is how much int8 moves three things:

- the indexer scores;
- the top-2048 set;
- the attention output.

The answer decides whether the server/GUI should default to `--dense-skip router,idx_k`.

**Answer.**
- **Effect on the selection.** int8 swaps a small, N-dependent share of the top-2048 keys for
  every query past the boundary: 0.7–2.2% in the isotropic scenario and 2.8–11% in the
  calibrated one, rising from 4K to 128K keys.
- **Comparison with fp8.** That is **0.26–0.48× the churn the fp8 indexer already has by
  design**, measured against an exact fp32 indexer.
- **No bias toward worse keys.** int8 does not move the selection further from the exact one.
  The overlap with the exact top-2048 is unchanged to ±0.003 in every cell, so int8 re-rolls
  near-ties at the boundary.
- **Attention.** When the attention is aligned with the indexer (what DSA trains for), the
  displaced keys carry 0.02–5% of the attention mass. The DSA-layer output moves 0.41–0.70× as
  much as under the fp8 deviation.
- **Verdict.** int8 is very probably harmless. Keeping `idx_k` exact costs ≈ nothing, though
  (§5), and outputs are bitwise identical below 2,049 tokens. **Recommendation: the server/GUI
  default `advanced.dense_skip` should be `router,idx_k`, always (no ctx threshold needed).** The
  engine CLI default should follow if the parent's real-weight check (REPORT-longctx.md §4)
  returns "skip idx_k".

## 1. Method

The tool is `tools/longctx_quant_study.cpp`:

- `make -f tests/longctx.mk quant-study` runs the full study (2K–128K keys, ~15 s on 18 cores);
- `quant-study-quick` runs ≤ 8K keys;
- `--calib` prints only the calibration lines.

The study uses no checkpoint. Weights and activations are synthetic, and everything downstream
of the two projections is the engine's own CPU reference code (`src/core/cpu_ops.cpp`):

```
key    k_raw = Wk x                -> ref::indexer_k_encode (LayerNorm w/b eps 1e-6, bf16, fp8 e4m3 + pow2 scale)
query  q = Wq_b LayerNorm(x)       (FP8 block-32 weights: NOT touched by --dense int8)
       w = Wp x                    -> ref::indexer_q_quant
score  ref::indexer_scores (fp64)  -> ref::topk_select (top-2048, ties -> lower position)
attn   16 heads x 256 over fp8 K/V planes (ref::kv_plane_encode / decode)
```

**Variants, all compared with R:**

| | idx_k weights | indexer |
|---|---|---|
| **R** (reference = `--dense-skip router,idx_k`) | BF16 as stored | engine fp8 |
| **int8 g128** (engine default) | `quantize_i8_rows`, group 128, dequantized | engine fp8 |
| **4× int8 error** (stress) | R + 4·(int8 − R), ≈ 2 bits fewer | engine fp8 |
| **fp32 indexer** ("exact") | BF16 | LayerNorm + bf16 keys, fp32 q, **no fp8**: the noise floor the shipped fp8 design already accepts |

**Data.**
- Keys at every position 0..N−1 and queries at the last 24 positions, for N = 2,048, 4,096,
  8,192, 32,768 and 131,072 (prefixes of one 128K sequence).
- Indexer input x = RMSNorm(z + 0.8·topic)·γ: z is i.i.d. Gaussian, and 256-token segments share
  one of 32 topics. Same-topic keys score high, so at 128K about 4,096 keys compete for the 2,048
  slots.
- The indexer is "trained-like": `wk` and every `wq_b` head share a 128-d projection P, plus
  independent noise, so queries and keys live in an aligned space.

**Two scenarios.** Real activations put a projection's output error about 3× below its weight
error, for every dense class (REPORT-dense-quant §3). Isotropic inputs cannot reproduce that, so:

| scenario | x | wk weight rel-L2 (int8) | k-projection output rel-L2 (int8) |
|---|---|---|---|
| iso | isotropic | 6.50e-3 | 6.48e-3 (≈ 3× the real one: conservative) |
| matched | + 4 massive activation channels (\|x\| 40 before RMSNorm), their weight columns 3× wider; tuned by an 8-point `--calib` sweep | 6.81e-3 | 2.31e-3 |
| **real idx_k** (REPORT-dense-quant, `--dense-check`, 32 steps of real activations) | | **6.99e-3** | **2.23e-3** |

**Two attention regimes for the main MQA**, so the attention effect is bracketed rather than
assumed:
- **diffuse** (pessimistic): this is the engine's sparse MQA, q·k/√256. The main q is weakly
  aligned with the indexer query, so the logits spread ~1 and about 1,100–1,200 effective keys
  of the 2,048 are attended. A boundary key weighs about as much as the top key. V is i.i.d.,
  so swapping m keys moves the output by about √(2m/2048).
- **aligned** (optimistic, and what DSA trains for, since the indexer is distilled from the
  main attention): logits_h(s) = κ_h·z(s) + N(0,1). z is R's indexer score standardized over the
  visible keys, and κ_h = 1..4 over the heads, giving 10–350 effective keys. Keys at the
  boundary carry little mass.

**Metrics, per query row versus R:**
- indexer score rel-L2 over the visible keys;
- top-2048 overlap;
- P(row has ≥ 1 displaced key) and the number of displaced keys;
- overlap with the exact (fp32-indexer) selection;
- R's attention mass on the displaced keys;
- the attention-output rel-L2.

## 2. Results (seed 2026, 24 query rows per cell)

**Selection: displaced R-top-2048 keys per query row (mean / max), and overlap with the exact
selection:**

| N | scenario | int8 g128 | 4× int8 error | fp32 indexer (fp8 floor) | int8 / floor | overlap with exact: R → int8 |
|---|---|---|---|---|---|---|
| 2,048 | both | 0 / 0 | 0 / 0 | 0 / 0 | — | 1.0000 → 1.0000 |
| 4,096 | iso | 13.4 / 29 | 29.1 / 51 | 28.0 / 46 | 0.48 | 0.9863 → 0.9865 |
| 8,192 | iso | 17.0 / 28 | 39.8 / 63 | 35.1 / 58 | 0.48 | 0.9828 → 0.9820 |
| 32,768 | iso | 33.3 / 58 | 86.3 / 138 | 73.2 / 132 | 0.45 | 0.9643 → 0.9639 |
| 131,072 | iso | 44.9 / 78 | 100.8 / 184 | 107.0 / 176 | 0.42 | 0.9478 → 0.9470 |
| 4,096 | matched | 57.0 / 68 | 134.3 / 151 | 205.4 / 231 | 0.28 | 0.8997 → 0.8996 |
| 8,192 | matched | 100.7 / 119 | 245.1 / 267 | 381.3 / 419 | 0.26 | 0.8138 → 0.8113 |
| 32,768 | matched | 156.1 / 176 | 368.8 / 411 | 567.3 / 642 | 0.28 | 0.7230 → 0.7220 |
| 131,072 | matched | 232.6 / 261 | 537.1 / 587 | 824.8 / 895 | 0.28 | 0.5973 → 0.5993 |

- Every query row past the boundary has at least one displaced key (P = 1.00 in every cell
  with N > 2,048).
- Score rel-L2 against R: int8 1.6–2.4e-2 (iso) and 2.1–2.9e-3 (matched); the fp8 floor is
  2.8–4.4e-2 and 6.4–7.6e-3.
- At N = 2,048, int8 already moves the scores (1.95e-2 / 2.87e-3) but the selection not at all:
  this is the control.

**Attention: R's mass on the displaced keys (mean) and the DSA attention-output rel-L2 (mean /
max):**

| N | scenario | diffuse: int8 mass / out | diffuse: floor out | aligned: int8 mass / out | aligned: floor out | aligned int8 / floor |
|---|---|---|---|---|---|---|
| 4,096 | iso | 5.1e-3 / 8.5e-2 | 1.3e-1 | 2.2e-4 / 1.3e-3 (max 2.6e-2) | 2.3e-3 | 0.57 |
| 8,192 | iso | 6.5e-3 / 9.2e-2 | 1.3e-1 | 1.9e-4 / 4.6e-4 (max 8.6e-3) | 6.6e-4 | 0.70 |
| 32,768 | iso | 1.6e-2 / 1.5e-1 | 2.3e-1 | 3.3e-3 / 1.9e-2 (max 1.3e-1) | 2.9e-2 | 0.66 |
| 131,072 | iso | 2.1e-2 / 1.9e-1 | 3.0e-1 | 1.0e-2 / 7.0e-2 (max 2.4e-1) | 1.1e-1 | 0.64 |
| 4,096 | matched | 2.6e-2 / 2.3e-1 | 4.4e-1 | 2.8e-3 / 5.3e-3 (max 8.8e-3) | 1.1e-2 | 0.48 |
| 8,192 | matched | 4.7e-2 / 2.9e-1 | 5.6e-1 | 7.5e-3 / 9.5e-3 (max 1.9e-2) | 2.0e-2 | 0.48 |
| 32,768 | matched | 7.4e-2 / 3.8e-1 | 7.3e-1 | 2.5e-2 / 3.9e-2 (max 5.6e-2) | 8.5e-2 | 0.46 |
| 131,072 | matched | 1.1e-1 / 4.7e-1 | 8.7e-1 | 5.2e-2 / 8.6e-2 (max 1.1e-1) | 2.1e-1 | 0.41 |

The diffuse-regime output numbers are large for every variant, the fp8 floor included. With
near-uniform attention over i.i.d. V, the output is a small vector, and any key swap is a large
relative change of it. In that regime the absolute values mean little; the ratio to the floor
is what carries information.

## 3. Reading

1. **No effect at ≤ 2,048 keys**, by construction. This matches REPORT-dense-quant.
2. **The effect grows with N.** More keys compete near the 2,048th score, so the boundary is
   denser: the number of displaced keys roughly doubles from 4K to 128K.
3. **It stays a constant fraction of the fp8 floor:**
   - 0.42–0.48 (iso) and 0.26–0.28 (matched) in displaced keys;
   - 0.41–0.70 in aligned attention output.

   The fp8 indexer is not a choice the engine made: it is the model's reference arithmetic
   (`dsa_ref.py`), so the model's long-context quality already includes that much boundary
   churn.
4. **int8 is unbiased.** The overlap with the exact selection is the same with and without it,
   to ±0.003, even under the 4× stress. int8 swaps keys within the near-tie band the fp8
   indexer already scrambles; it does not push good keys out in favour of worse ones.
5. **No cliff.** The 4× stress lands at about the fp8 floor (displaced keys 1.0–1.2× the floor
   in iso, 0.65 in matched).

   The same mechanism shows up between backends: the Metal and CPU forwards of the long-context
   test model select differently in 5% of rows, from 1e-7-level arithmetic differences that
   flip fp8 codes (REPORT-longctx.md §2.6). Discrete top-k selection is noisy at the boundary
   whatever the precision.

## 4. Assumptions and limits

- **The statistics are synthetic.** They are calibrated on two real numbers: the weight and
  output rel-L2. The real indexer's score distribution near the 2,048th key, which sets the
  boundary density, is not known.
- **The matched scenario is probably pessimistic.** Its keys share a large token-independent
  component, so the scores are flat: the fp8 indexer's overlap with the exact selection is only
  0.60 at 128K. A trained indexer whose own fp8 rounding scrambled 40% of its selection would be
  a poor indexer. The iso scenario (0.95) is likely closer.
- **This is one layer, not the model.** The study measures a DSA layer's attention output. The
  model's logits integrate 8 DSA layers in a deep residual stack, so the model-level effect has
  to be measured on real weights. `tools/longctx_bench.sh` (check section) does that with
  teacher-forced logits.
- **The 4× stress is an error-scaling probe, not another quantizer.** Per-row int8 (one scale per
  3,072 columns) is only 1.3× worse than g128 on isotropic weights (8.6e-3 vs 6.5e-3), so it
  makes a weaker probe.
- **Scope.** `wq_b` (FP8 at load), the fp8 indexer, the top-k kernels and the KV planes are the
  same in every variant. Only `idx_k` changes.

## 5. Recommendation

| option | cost | output |
|---|---|---|
| keep `idx_k` int8 (today's default) | — | ≈ 0.3–0.5× extra fp8-like boundary churn past 2,048 tokens; unbiased |
| `--dense-skip router,idx_k` | +3.6 MB resident (BF16 7.3 MB vs int8 3.6 MB + scales); +3.6 MB read per decode step ≈ 10 µs at ~400 GB/s (0.03% of a ~40 ms step); prefill: negligible | bitwise identical below 2,049 tokens; exact `idx_k` above |

- **Server / GUI:** default `advanced.dense_skip = "router,idx_k"`, always. A ctx threshold buys
  nothing: below 2,049 tokens both settings give bitwise-identical output, and the cost is
  ~10 µs/token. This follows the router precedent (REPORT-dense-quant §3): a discrete top-k was
  kept BF16 for ≈ 0.3 ms/step.
- **Engine CLI default:** leave `router` until the parent runs `tools/longctx_bench.sh`.
  - Check section "int8 ok" at 4K / 8K / 32K: either default is fine; keep the CLI as is.
  - "skip idx_k": change `dense_quant_skip`'s default to `router,idx_k` too. That is a one-line
    change in the EngineConfig / CLI default.
