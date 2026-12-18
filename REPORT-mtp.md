# REPORT-mtp — Lever 1: MTP draft chaining on real weights

Branch `mtp-fix`, based on `8827cc3`. Weights: `/Users/razvan-constantinbotezatu/nemo-engine/weights`, read-only. Every
real-weight run went through `tools/realrun_lock.sh`, one at a time.

## Verdict

| target | result |
|---|---|
| reconstruct the real MTP contract from the fork + vLLM proposer | **done** — every claim has a file:line citation (§1) |
| fix `mtp.*` / model MTP path | **one contract bug**: the shortcut-MoE input was read after attention instead of before. The chaining rule itself was already right. Also removed the full-model GDP re-forward on partial accept (§3) |
| ≥ 50-60 % acceptance at depth 1 | **met on natural text**: depth 1 0.561 (depth-1-only drafting), 0.688 (depth 2), 0.594 (depth 3). Teacher-forced depth-1 sampled acceptance went 0.310 → 0.481 (§4.1). **Not met on the prescribed synthetic-id prompt**: 0.148. That prompt is random token ids, and even the teacher-forced draft/target agreement is only 3-7 % there (§4.4) |
| tokens/step ≥ 2 | **met on natural text**: 2.00 at depth 2 and depth 3 (64-token runs). 1.74 / 1.84 in the 256-token runs |
| MTP-on decode faster than plain | **NOT met**. Best measured: 23.05 tok/s (depth 1, run m1) vs 25.53 plain in the same session. In the clean final matrix: 19.74 (depth 2) vs 22.17 plain. Remaining cause, measured in §5: on this engine each extra verified token costs +20.5 ms of routed-MoE work (+77 µs per extra expert). Break-even needs depth-1 acceptance ≥ ~0.72, or a cheaper per-expert path |

`--mtp off` stays the CLI default. `--mtp on` runs the fixed path.

## 1. The reconstructed contract (fork `github.com/mistral/Mistral5-NemoChonk-Preview` @ `16916ca8d880553d3fa46e40715654c1b6d2f2c3`)

How it was read: a sparse, blob-filtered clone into `build/refsrc/fork/` (gitignored), as in
REPORT-crosscheck.md. The fork *is* the vLLM tree, so the proposer code was cloned with it:
`vllm/v1/worker/gpu/spec_decode/{mtp,target_dependent_ar,autoregressive,eagle}/`. All paths
below are relative to the fork root. "mtp.py" means `vllm/models/mistral/mistral_large5/nvidia/mtp.py`.
"tdar.py" means `vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py`.

| question | answer | citation |
|---|---|---|
| which drafter | `MistralLarge5MTP`, one shared module run `depth` times (`n_predict=1`, `mtp_depth=3`). Uses the single-module sequential path, not MultiModuleMTP | `vllm/transformers_utils/configs/mistral.py:887-899`; `spec_decode/mtp/config.py:33-41` |
| proposer | `MTPSpeculator` ⊂ `TargetDependentARSpeculator` | `spec_decode/mtp/speculator.py:12`; tdar.py:23-28 |
| hidden-state input, step 1 | the target's returned `last_hidden_states` = **post-final-norm** (`wide_residual_readout.read_normed(streams, self.norm)`), copied for every verify token | `nvidia/model.py:831`; tdar.py:148-154, 184 |
| token input, step 1 | target input ids **shifted by one**, with the newly sampled token in the last slot. Row P = (h_P, x_{P+1}) predicts x_{P+2} | tdar.py:483-492, 352-355 |
| norm strategy | params `mtp.norm_strategy = "megatron"` (released params.json): `norm_e(embed)` and `norm_h(h)` before the projection | mtp.py:226-233, 283-286 |
| projection | `eagle_linear(cat([inputs_embeds, hidden_states]))`: **embed first** | mtp.py:107-117, 288 |
| token embedding source | the target's embedding (shared; `has_own_embed_tokens=False`) | mtp.py:219, 303, 437-438 |
| block | single residual stream: `residual = x`, `a = input_layernorm(x)`, `attn`, `normed_ffn, residual = post_attention_layernorm(attn_out, residual)` (fused add) | mtp.py:167-180 |
| **shortcut MoE input** | `shortcut_in = residual` is taken **before** the attention add (:178). `routed_in = shortcut_norm(shortcut_in)` feeds router AND routed down-projection; shared expert reads `normed_ffn` | mtp.py:178, 182-189; `nvidia/moe.py:431-453` (forward(ffn_input, router_input, down_proj_input)) |
| same rule in the trunk | the trunk's shortcut read is one of the block's **input** reads (pre-mixer streams) | `nvidia/model.py:415-445` (`input_reads`, `shortcut_read`) |
| output / logits | `x = self.norm(ffn_out, residual)` → `compute_logits` = shared `lm_head` with **no further norm**; soft_cap = `softmax_tanh_gating` (null for us) | mtp.py:293-297, 360-370, 399-400 |
| chaining, step j > 1 | the step's single returned tensor is both the logit hidden and the next step's `hidden_states` (**post-mtp_norm**). The sampled draft token becomes the next input id | tdar.py:330-337, 413-439 (`update_draft_inputs`, kernel :641-676) |
| MTP KV | its **own** attention layer + indexer (`layer_offset + i`, `has_indexer=True`). Drafter KV rows are written for every verify position, including rejected ones, and overwritten later | mtp.py:141-147, 256-267; tdar.py:142-147 |
| MTP DSA config | own `mtp.dsa` block: topk 2048, 4×128 indexer, `fp8_kv_cache: false` (gap §6) | configs/mistral.py:902-930; params.json |
| verify | standard rejection sampling against the target's distributions at the n+1 verify positions (unchanged, `src/core/mtp.cpp`) | — |

Our pre-fix code already matched every row of this table except **shortcut MoE input**. The
"inferred" chaining rule (post-norm hidden, [e;h], first step from the post-final-norm trunk
hidden) is now confirmed by file:line instead of from memory.

The fork itself flags a property that matters for depth > 1: `spec_decode/mtp/config.py:94-103` warns that
`num_speculative_tokens > 1 "will run multiple times of forward on same MTP layer, which may
result in lower acceptance rate"`. Our depth-2/3 acceptance (0.45 / 0.44 conditional) is
consistent with that.

Ambiguity noted, not acted on: `post_attention_layernorm(attn_out, residual)` dispatches
`fused_add_rms_norm.maybe_inplace` (`vllm/model_executor/layers/layernorm.py:90`). An in-place
implementation would also update the tensor `shortcut_in` aliases. I followed the code's evident
intent (block input, the same rule as the trunk's `input_reads`). Real weights agree:
pre-attention scores much higher than post-attention (§4.1).

## 2. Root causes of "1.9 % acceptance"

1. **Bug — shortcut MoE read the wrong residual.** `mtp_step` normed `x + attn_out` with
   `shortcut_moe_pre_norm` instead of the block input `x`. The real checkpoint has
   `mtp.shortcut_moe: true`, so router selection and routed down-projection were wrong on every
   draft. The synthetic test model had `shortcut_moe: false` / `eagle`, so no test covered it.
2. **Measurement — the bench prompt is random token ids.** With random context both the target
   and the drafter predict noise. Even teacher-forced, the agreement is 3-7 % (§4.4), and the
   decode acceptance on that prompt is 0.056 before and after the fix. It is not a usable
   acceptance metric. A natural-text prompt shows the real behaviour (§4).
3. **Cost — a full-model re-forward on every partial accept**, about 35-40 ms/step. GDP state
   cannot be truncated, so the old commit restored the snapshot and re-ran the whole model over
   k+1 tokens.

## 3. Code changes

- `src/core/model.cpp` `NemoModel::mtp_forward` (`mtp_step` = n = 1):
  - **Fix:** the shortcut router + down-projection input is `shortcut_norm(x)` with `x` = block input (pre-attention). It is issued before the mixer, as in the trunk.
  - Batched over n rows; the lm head runs only for the last row, and only if logits are requested.
  - The `megatron` input norms run per row.
- `NemoModel::forward_verify` + `rollback_verify` (new): the verify forward keeps every GDP layer's projected inputs in the workspace. On a partial accept, rollback restores the GDP snapshot and re-runs **only the GDP recurrences** (same `gdp_mixer` op, same inputs) over the k+1 kept tokens, then truncates KV/indexer and sets `last_hidden`. This replaces the full-model re-forward. Commit went from 39.6 ms/step to 2-4 ms/step.
- `MtpSession` changes:
  - `verify` → `forward_verify`; `commit_target` → `rollback_verify`.
  - `commit_draft` → one batched MTP pass without lm head over the k accepted rows.
  - `start` runs the prompt catch-up as batched MTP passes without lm head, and the lm head on the last prompt token only. This was 1 MTP step + full lm head per prompt token before.
- `MtpSession::probe` (new, diagnostic): teacher-forced depth-1..3 draft quality over a prompt:
  - greedy agreement with the target;
  - expected sampled acceptance Σ min(p, q);
  - accuracy vs the true next token;
  - the target's own top-1 ceiling.
- `NemoModel::set_mtp_debug(bits)`: A/B-only switches used by the probe and the sensitivity test: pre-fix shortcut, swapped concat, pre-final-norm hidden, no input norms. 0 = contract.
- `src/main.cpp`: `--mtp-depth N` (1..3, default 3, unchanged), `--prompt-file F` (bench: BOS + tokenized text), `--mtp-probe` (bench, diagnostic), and a per-step stats line (draft / verify / commit ms, rollbacks, acceptance at depth). `--mtp` default stays **off**; help text corrected (it was truncated).
- `src/core/mtp.hpp`, `src/core/model.hpp`: contract comments rewritten with the citations above. The old "UNCERTAINTY: proposer not in the clone" note is resolved.
- `tools/mtp_prompt_en.txt`: the natural-text prompt used for every "en" measurement.
- Tried and **reverted**: a multi-token dense matvec kernel (weights loaded once per 8 tokens).
  A microbenchmark showed the existing kernel already amortizes. An 805 MB BF16 matvec takes
  2.32 / 2.18 / 2.10 / 2.07 ms at n = 1 / 2 / 3 / 4 with the old kernel, vs 2.16 / 3.37 / 3.49 / 3.40
  with the new one. So dense weight re-reads are *not* the verify cost. Only the bitwise
  batching-invariance test was kept.

## 4. Measurements (verbatim; Metal, arena 24576, prompt 64, tokens 64 unless noted)

The stats label `GDP re-forwards` in these lines was renamed afterwards to `partial-accept
rollbacks (GDP replay)`; it counts the same thing (k < n steps). Prefill times vary 4-14 s
between sessions with system load (other worktrees), so read decode figures within a session.

### 4.1 Teacher-forced probe, natural text (one process, prompt 96 of `tools/mtp_prompt_en.txt`)

```
[mtp-probe] fork contract (fixed)          target top1==next 0.621 | d1 n=95 greedy 0.463 sampled 0.481 true 0.389 | d2 n=94 greedy 0.298 sampled 0.377 true 0.298 | d3 n=93 greedy 0.247 sampled 0.288 true 0.215
[mtp-probe] pre-fix: shortcut post-attn    target top1==next 0.621 | d1 n=95 greedy 0.284 sampled 0.310 true 0.232 | d2 n=94 greedy 0.170 sampled 0.220 true 0.160 | d3 n=93 greedy 0.140 sampled 0.167 true 0.118
[mtp-probe] A/B: concat [h;e]              target top1==next 0.621 | d1 n=95 greedy 0.000 sampled 0.002 true 0.000 | d2 n=94 greedy 0.000 sampled 0.009 true 0.000 | d3 n=93 greedy 0.000 sampled 0.022 true 0.011
[mtp-probe] A/B: trunk h pre-final-norm    target top1==next 0.621 | d1 n=95 greedy 0.442 sampled 0.437 true 0.421 | d2 n=94 greedy 0.266 sampled 0.334 true 0.266 | d3 n=93 greedy 0.194 sampled 0.258 true 0.194
[mtp-probe] A/B: no norm_e/norm_h          target top1==next 0.621 | d1 n=95 greedy 0.095 sampled 0.077 true 0.095 | d2 n=94 greedy 0.021 sampled 0.033 true 0.011 | d3 n=93 greedy 0.011 sampled 0.028 true 0.011
```

The fork contract scores highest on every depth-1 metric except one: the pre-final-norm variant's
`true` accuracy, 0.421 vs 0.389, on 95 rows. It loses on agreement with the target, which is what
acceptance depends on. Swapped concat and dropped input norms collapse. This independently
confirms §1 on real weights.

### 4.2 Before / after, final clean matrix (`build/mtp_runs/final.sh`; "before" = `8827cc3` + `--prompt-file` only)

```
=== before-rand-on: ./build/before/build/nemo --mtp on
bench: backend metal | prompt 64 tok, prefill 14370.3 ms (4.5 tok/s) | generated 64 tok in 54 steps, decode 8176.9 ms (7.70 tok/s)
[stats] MTP on: acceptance 0.056, 1.17 tok/step | KV 0.75 MB | RSS 26091.9 MB (peak 26091.8 MB)
=== before-en-on: ./build/before/build/nemo --mtp on --prompt-file build/mtp_runs/prompt_en.txt
bench: backend metal | prompt 64 tok, prefill 14726.0 ms (4.3 tok/s) | generated 64 tok in 38 steps, decode 5818.9 ms (10.83 tok/s)
[stats] MTP on: acceptance 0.219, 1.66 tok/step | KV 0.75 MB | RSS 25818.7 MB (peak 25818.7 MB)
=== after-rand-on: ./build/nemo --mtp on
bench: backend metal | prompt 64 tok, prefill 13649.9 ms (4.7 tok/s) | generated 64 tok in 54 steps, decode 6492.9 ms (9.70 tok/s)
[stats] MTP on: acceptance 0.056, 1.17 tok/step | KV 0.75 MB | RSS 26610.1 MB (peak 27287.2 MB)
[stats] MTP step: draft 20.7 ms, verify 96.9 ms, commit 2.2 ms (per step) | GDP re-forwards 54/54 steps | acceptance at depth 0.148 0.125 0.000
=== after-rand-off: ./build/nemo --mtp off
bench: backend metal | prompt 64 tok, prefill 13606.0 ms (4.7 tok/s) | generated 64 tok in 63 steps, decode 2742.7 ms (22.97 tok/s)
=== after-en-off: ./build/nemo --mtp off --prompt-file build/mtp_runs/prompt_en.txt
bench: backend metal | prompt 64 tok, prefill 13787.3 ms (4.6 tok/s) | generated 64 tok in 63 steps, decode 2841.4 ms (22.17 tok/s)
=== after-en-d1: ./build/nemo --mtp on --mtp-depth 1 --prompt-file build/mtp_runs/prompt_en.txt
bench: backend metal | prompt 64 tok, prefill 13804.7 ms (4.6 tok/s) | generated 65 tok in 41 steps, decode 3374.8 ms (18.96 tok/s)
[stats] MTP on: acceptance 0.561, 1.56 tok/step | KV 0.76 MB | RSS 24381.8 MB (peak 24381.7 MB)
[stats] MTP step: draft 7.7 ms, verify 70.7 ms, commit 3.5 ms (per step) | GDP re-forwards 18/41 steps | acceptance at depth 0.561 0.000 0.000
=== after-en-d2: ./build/nemo --mtp on --mtp-depth 2 --prompt-file build/mtp_runs/prompt_en.txt
bench: backend metal | prompt 64 tok, prefill 13921.9 ms (4.6 tok/s) | generated 65 tok in 32 steps, decode 3242.8 ms (19.74 tok/s)
[stats] MTP on: acceptance 0.500, 2.00 tok/step | KV 0.76 MB | RSS 24546.7 MB (peak 24546.6 MB)
[stats] MTP step: draft 13.1 ms, verify 83.7 ms, commit 4.1 ms (per step) | GDP re-forwards 22/32 steps | acceptance at depth 0.688 0.455 0.000
=== after-en-d3: ./build/nemo --mtp on --mtp-depth 3 --prompt-file build/mtp_runs/prompt_en.txt
bench: backend metal | prompt 64 tok, prefill 14537.8 ms (4.4 tok/s) | generated 65 tok in 32 steps, decode 3710.0 ms (17.25 tok/s)
[stats] MTP on: acceptance 0.333, 2.00 tok/step | KV 0.76 MB | RSS 25141.8 MB (peak 25141.7 MB)
[stats] MTP step: draft 20.0 ms, verify 91.5 ms, commit 3.8 ms (per step) | GDP re-forwards 28/32 steps | acceptance at depth 0.594 0.474 0.444
```

(`build/mtp_runs/prompt_en.txt` == `tools/mtp_prompt_en.txt`.)

| prompt 64 / tokens 64 | decode tok/s | acceptance (d1 / d2 / d3) | tok/step |
|---|---|---|---|
| task baseline, plain (`--mtp off`) | 23.3 | — | 1 |
| task baseline, `--mtp on` | 7.7 | 0.056 overall | — |
| before, synthetic ids, mtp on | 7.70 | 0.056 overall | 1.17 |
| after, synthetic ids, mtp on (d3) | **9.70** | 0.148 / 0.125 / 0 | 1.17 |
| after, synthetic ids, mtp off | 22.97 | — | 1 |
| before, English, mtp on (d3) | 10.83 | 0.219 overall | 1.66 |
| after, English, d1 | 18.96 | **0.561** | 1.56 |
| after, English, d2 | **19.74** | **0.688** / 0.455 | **2.00** |
| after, English, d3 | 17.25 | 0.594 / 0.474 / 0.444 | **2.00** |
| after, English, mtp off | 22.17 | — | 1 |

On the same English prompt at the same depth (3), the fix takes decode from 10.83 to 17.25 tok/s
(+59 %) and acceptance from 0.219 to 0.333.

Earlier session, same build, less loaded system (run m1, 64/64):
`en-off 25.53 tok/s`, `en-d1 23.05 tok/s (acceptance 0.561, 1.56 tok/step; draft 6.9 / verify 58.1 / commit 2.3 ms)`,
`en-d2 22.15 tok/s (0.688 / 0.455, 2.00 tok/step)`, `rand-off 23.61`.

### 4.3 Steady state, 256 tokens (run m2, English, same build)

```
=== en256-off: --mtp off
bench: backend metal | prompt 64 tok, prefill 7587.1 ms (8.4 tok/s) | generated 256 tok in 255 steps, decode 10006.1 ms (25.48 tok/s)
=== en256-d1: --mtp on --mtp-depth 1
bench: backend metal | prompt 64 tok, prefill 7681.6 ms (8.3 tok/s) | generated 256 tok in 164 steps, decode 11402.5 ms (22.36 tok/s)
[stats] MTP on: acceptance 0.555, 1.55 tok/step | KV 1.89 MB | RSS 25926.2 MB (peak 25926.0 MB)
[stats] MTP step: draft 6.9 ms, verify 59.9 ms, commit 2.3 ms (per step) | GDP re-forwards 73/164 steps | acceptance at depth 0.555 0.000 0.000
=== en256-d2: --mtp on --mtp-depth 2
bench: backend metal | prompt 64 tok, prefill 7620.8 ms (8.4 tok/s) | generated 257 tok in 147 steps, decode 14651.8 ms (17.47 tok/s)
[stats] MTP on: acceptance 0.371, 1.74 tok/step | KV 1.90 MB | RSS 25962.6 MB (peak 26033.3 MB)
[stats] MTP step: draft 14.2 ms, verify 81.1 ms, commit 3.9 ms (per step) | GDP re-forwards 115/147 steps | acceptance at depth 0.524 0.416 0.000
=== en256-d3: --mtp on --mtp-depth 3
bench: backend metal | prompt 64 tok, prefill 7557.5 ms (8.5 tok/s) | generated 259 tok in 140 steps, decode 17189.9 ms (15.01 tok/s)
[stats] MTP on: acceptance 0.281, 1.84 tok/step | KV 1.91 MB | RSS 26014.1 MB (peak 26194.7 MB)
[stats] MTP step: draft 20.3 ms, verify 97.8 ms, commit 4.2 ms (per step) | GDP re-forwards 127/140 steps | acceptance at depth 0.521 0.438 0.406
```

### 4.4 Why the synthetic-id prompt cannot reach the target

Probe on the bench's synthetic prompt (fixed vs pre-fix, first build of the probe):
```
[mtp-probe] shortcut input pre-attn (fork contract):  | d1 n=63 greedy 0.032 sampled 0.066 | d2 n=62 greedy 0.048 sampled 0.071 | d3 n=61 greedy 0.033 sampled 0.067
[mtp-probe] shortcut input post-attn (pre-fix):       | d1 n=63 greedy 0.000 sampled 0.058 | d2 n=62 greedy 0.016 sampled 0.055 | d3 n=61 greedy 0.016 sampled 0.047
```
With random ids as context, even perfectly teacher-forced drafts agree with the target only
3-7 % of the time. The decode acceptance on that prompt is 0.056 before and after: the same
9/162 accept pattern under the fixed seeds. The drafts there are dominated by one near-certain
token for both heads. So the synthetic-id bench measures speed, not draft quality. Use
`--prompt-file` (or chat) for acceptance.

## 5. Why MTP-on is still slower than plain (the remaining hypothesis, quantified)

Per-forward layer time, p50 over the run's forwards (debug logs `build/mtp_runs/prof-{off,d1}.jsonl`, English):

```
prof-off.jsonl  ('decode', 1) count 63 fwd us p50 38537 dense=17 dsa=244 gdp=573 moe=31170 readout=6231
prof-d1.jsonl   ('verify', 2) count 41 fwd us p50 63666 dense=19 dsa=248 gdp=671 moe=51697 mtp=8659 readout=10456
```

The second verified token adds **+20.5 ms MoE** and **+4.2 ms readout**. Everything else is flat.
512 experts with top-10 routing means consecutive tokens share few experts: a 2-token verify
evaluates up to 20 experts/layer (the union of two top-10 sets; not counted per layer here)
instead of 10. Assuming ~9.5 extra per layer × 28 MoE layers, each extra expert evaluation
costs ~77 µs (derived, not directly timed). Streaming its 3.34 MB at the measured ~370 GB/s
would take ~9 µs. So the routed-expert path
has ~65-70 µs of per-expert overhead: host routing/pin/fetch, dispatch, and the occasional
NVMe miss. Speculation amortizes almost nothing on this MoE until that overhead drops.

Cost model (m1/m2 numbers):
- plain decode ≈ 39 ms/token;
- depth-1 MTP step = draft 6.9 + verify ~59 + commit 2.3 ≈ 68 ms for (1 + a) tokens;
- break-even needs **a ≥ ~0.72**, and we measure 0.555-0.561.

Depth 2/3 are worse, since each extra draft adds ~6.5 ms of draft cost and ~15-20 ms of verify cost.

What would flip it, in order of expected effect (none of these is MTP code):
1. Per-expert overhead in `moe_finish` / the arena pin+dispatch path (REPORT-batching's
   remaining gap). The MoE union for n tokens is unavoidable, but 77 µs → ~20 µs per expert
   makes depth 1 a clear win at a = 0.56.
2. The verify readout: n = 2 costs 10.5 ms vs 6.2 ms for n = 1, even though the bare matvec
   costs the same at n = 1..4 (§3, microbenchmark). Look at the host-output path of
   `logits_all` (`mm` into a non-registered `std::vector`).
3. Lever 3 of the live run (an fp8 lm head) also cuts the draft: each draft step's 262k×3072
   BF16 lm head is ~4-5 ms of its ~7 ms.
4. With those, prefer `--mtp-depth 1` (or 2). Depth 3 never wins on these acceptances.

## 6. Tests

- New `tests/test_orchestrator.cpp` **"MTP chaining contract: megatron + shortcut head vs
  reference"**. It uses a synthetic model with the released checkpoint's MTP shape
  (`MiniDims::mtp_real`: `norm_strategy megatron`, `shortcut_moe true`, `mtp_norm_e/h`, MTP
  `shortcut_moe_pre_norm`) and an independent `RefModel::MtpRef` written from mtp.py. It pins:
  - first draft = MTP(post-final-norm trunk h_{L-2}, seq[L-1]): bitwise;
  - a 3-deep greedy chain's logits (rel 0.0) and drafts equal the reference;
  - **sensitivity**: the pre-fix shortcut (rel 0.53) and a swapped concat (rel 1.47) are both detected;
  - batched `mtp_forward` == row-by-row `mtp_step` (bitwise);
  - a sampled decode with GDP-replay rollbacks leaves KV/indexer/GDP == a fresh prefill.
- `tests/test_metal_equiv.cpp`: matmul n ∈ {1,7,8,9,13,20} == per-token Metal calls, bitwise
  (the batching invariance that multi-token verify relies on).
- Existing suites, all green: orchestrator 13/13 (opt + ASan/UBSan), metal 11/11 (opt + san),
  kvsam 18/18, diag 11/11 + 6/6.
  - The existing MTP tests (greedy == golden, oracle partial/all-accept rollback == fresh prefill,
    sampled determinism, chain replay) pass unchanged. They now exercise `rollback_verify`
    instead of the re-forward. Their "re-forwards" counter now counts rollbacks.
- Adapted, with the reason: `tests/test_diag.py` `test_chat_mtp` and `test_bench_schema`
  failed already on `8827cc3`. They assert "MTP on by default" and expect `mtp` layer events,
  but `ed8a277` flipped the CLI default to off without updating them. They now pass `--mtp auto`
  explicitly. With MTP enabled, the bench schema test also exposed that the new GDP replay's
  kernels had no layer context. Fixed in code (`Attrib` → GDP layer), not in the test.

## 7. Gaps

- **Speed target not met** (§5). The remaining cost is engine-level MoE/readout overhead, not MTP.
- The MTP attention stores its KV as **fp8**. The checkpoint's `mtp.dsa.fp8_kv_cache` is `false`
  (bf16 KV in the fork); `read_dsa` ignores the flag. This is a small precision gap on draft
  quality only; target correctness is unaffected. Fixing it needs a bf16 KV row format in the
  DSA kernels.
- No published acceptance numbers for this checkpoint exist in the fork (searched
  `tests/v1/e2e/spec_decode/**` and `docs/features/speculative_decoding/`). 0.56 / 0.69 at
  depth 1 (T = 1, min_p 0.005) cannot be compared with a reference figure.
- Acceptance is measured at the model-card sampling defaults (T = 1). Greedy acceptance is
  higher by construction but was not benchmarked in decode; the probe reports greedy agreement.
- The `maybe_inplace` aliasing question (§1) is settled empirically, not by reading the op's
  inplace implementation.
- `--mtp-depth` defaults to 3 (the checkpoint's depth). Depth 1-2 measured better, but per the
  task the parent decides defaults.
- Prefill wall times in these logs vary 2-3× between sessions with system load. Prefill was not a target here. The MTP-on
  prefill no longer runs one lm head per prompt token, and its MTP catch-up is batched.

## 8. Reproduce

```bash
make -f tests/diag.mk nemo
W=/Users/razvan-constantinbotezatu/nemo-engine/weights
tools/realrun_lock.sh ./build/nemo bench --weights-dir $W --backend metal --mtp on --prompt 64 --tokens 64 --log-level warn --kernel-events off
tools/realrun_lock.sh ./build/nemo bench --weights-dir $W --backend metal --mtp on --mtp-depth 1 --prompt 64 --tokens 64 \
    --log-level warn --kernel-events off --prompt-file tools/mtp_prompt_en.txt
# teacher-forced contract A/B (fork contract vs pre-fix vs alternatives), then the run:
tools/realrun_lock.sh ./build/nemo bench --weights-dir $W --backend metal --mtp on --prompt 96 --tokens 16 \
    --log-level warn --kernel-events off --mtp-probe --prompt-file tools/mtp_prompt_en.txt
tests/run_orchestrator.sh && tests/run_metal.sh && tests/run_diag.sh all
```
