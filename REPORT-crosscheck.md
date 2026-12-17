# Cross-check of the GDP and router open questions against the public reference

Branch `crosscheck-ref`. This report settles the open questions in `REPORT-gdp.md` §2/§6 and
`REPORT-router.md` §1/§4 against the reference vLLM fork.

**Verdict: 1 DIFFER, now patched and tested; everything else AGREE.**

## Source and method

- **Reference.** `github.com/mistral/Mistral5-NemoChonk-Preview`, `main` @ `16916ca8d880553d3fa46e40715654c1b6d2f2c3`
  (commit 2026-12-17).
- **How it was read.** GitHub was reachable. I made a shallow, blob-filtered, sparse clone into
  `build/refsrc/fork/`, which is gitignored under `build/`. It holds only the model dirs, the
  layernorm, the fused-MoE config and the Mistral config adapter (5.6 MB).
- **Paths.** All `file:line` citations below are relative to the fork root, at that SHA.
- **Constraints.** No weights, safetensors, manifest or `params.json` were opened. All tests use
  synthetic numpy/C++ data.

### Which model in the fork is ours

The fork has two GDP model families, and they **serialize GDP keys differently**, so this choice
matters:

| family | checkpoint format | GDP projection tensors | k/v/beta channel order |
|---|---|---|---|
| `vllm/models/mistral/mistral_large5` (ML5) | Mistral consolidated (`params.json` + `layers.N.attention.wk`, …) | separate `wq wk wv wo_gate w_decay w_beta`, `q/k/v_conv1d`, `decay.A_log/dt_bias`, `o_norm` | **(h n d)** head-major |
| `vllm/models/nemotron_shortcut` | NVIDIA HF repack | one fused `in_proj` packed `[gate, v, k, q, beta, decay]` | (n h d) householder-major |

Our checkpoint uses the **native consolidated names** (`wq`, `wk` [9216,3072], `w_beta` [72,3072],
`wo_gate`, `o_norm`, `decay.A_log`, `attention_connection.*`, `router_biases`, `gate.weight`,
`shared_experts.*`). That is exactly the ML5 schema. Evidence:

- `vllm/transformers_utils/configs/mistral.py:41-43,65-67`: a native `params.json` with
  `hybrid_layer_pattern` and `gdp` is routed to `MistralLarge5ForCausalLM`.
- `vllm/models/mistral/mistral_large5/nvidia/model.py:234-273` (`_map_ml5_layer_subname`): maps
  `attention.decay.A_log`, `attention.wo.`, `*_connection` logits, `gate.`, `router_biases`,
  `shared_experts.`, `shortcut_moe_pre_norm.`.
- `model.py:1165-1178` (`_packed_weights_mapper`): stacks `wq, wk, wv, wo_gate` → `wqkv_gate`,
  `w_decay, w_beta` → `w_decay_beta`, and `q/k/v_conv1d` → `conv1d`. These are plain row
  concatenations.
- `prepare_ml5_weights` (`model.py:910-980`) only re-packs quantized tensors. **No row
  permutation of `wk`/`wv`/`w_beta` happens anywhere on the ML5 load path.**

**ML5 is therefore the primary reference.** `nemotron_shortcut` is cited only where it
independently confirms the math (recurrence order, norm). Its (n h d) order belongs to its own
fused `in_proj` repack (`nemotron_shortcut/nvidia/gdp.py:209-214,433-442,835-840`) and does not
apply to our tensors.

## Summary table

| # | question | ours before | reference (ML5 unless noted) | verdict | action |
|---|---|---|---|---|---|
| G1 | channel order of the 3 k/v/beta sets | (n h d) / (n h) (A2) | **(h n d) / (h n)**: `k.view(T, heads, NH, DK)` | **DIFFER** | patched kernel + ref + tests |
| G2 | decay before or after the 3 delta steps | before (A4) | before: decay on step 0 of the expanded stream, q read at last step | AGREE | none |
| G3 | o_norm group: per-head 64 vs global 1536 | G = 64 (A9) | `group_size=head_v_dim` = 64 | AGREE | none |
| G4 | output gate before or after the norm | `RMSNorm(o·silu(z))·w` (A8) | `norm_before_gate=False` → `rms_norm(x·silu(z))·w` | AGREE | none |
| R1 | bias placement | score space: `sigmoid(z)+b`, selection only | `keys = sigmoid(logits) + bias` | AGREE | none |
| R2 | mixing weights | unbiased sigmoid, renormalized over top-10 | `scores.gather(topk)/sum` | AGREE | none |
| R3 | shared-expert weight | 1, ungated | `update = shared_output + routed_output` | AGREE | none |
| R4 | `routed_scale` placement | at combine, weights sum to 1 | folded into the top-k weights, then latent RMSNorm | AGREE (equivalent) | combine contract corrected in docs (see R4) |

## GDP

### G1: channel order of the DeltaProduct key/value/beta sets → **DIFFER (patched)**

**Ours before.**
- `kernels/gdp/gdp_ref.py` `split_qkv` did `kc.reshape(T, NH, H, DK)`, and `gdp_gates` did
  `beta.reshape(T, NH, H)`.
- `kernels/gdp/gdp_kernels.metal:59` indexed `kv = (t*NH + j)*H + h`. That is channel
  `c = (j*H + h)*DK + d`, i.e. (n h d).

**Reference.**
- `vllm/models/mistral/mistral_large5/nvidia/gdp.py:938-959` (`_split_qkv`):
  ```python
  q, k, v = mixed_qkv.split([q_dim, k_dim, v_dim], dim=-1)
  ...
  k.view(num_tokens, self.local_k_heads, self.num_householder, self.head_k_dim),
  v.view(num_tokens, self.local_v_heads, self.num_householder, self.head_v_dim),
  ```
- `gdp.py:961-964` (`_beta_logits`): `beta.unflatten(-1, (self.local_v_heads, self.num_householder))`.
- `gdp.py:177-180,264-267,474-477,582-586`: every kernel entry documents
  `k: [tokens, heads, num_householder, key_dim]` and `beta: [tokens, value_heads, num_householder]`.
- `gdp.py:1536-1555,1465-1466`: the input comes straight from `wqkv_gate`, packed `[q | k | v | gate]`
  (`gdp.py:732-738`), and `w_decay_beta`, packed `[decay | beta]` (`gdp.py:742-748`). The k
  sub-block is the raw `wk` rows (`model.py:1171`), so **`wk` row `c` is head `c // (NH·DK)`, step
  `(c // DK) % NH`**. The same holds for `wv` with DV, and for `w_beta` row `h·NH + j`.
- **Consistency check.** Tensor parallelism uses `MergedColumnParallelLinear`, which shards each
  block contiguously. That only gives a rank whole heads if the layout is head-major. By
  contrast, `nemotron_shortcut`, whose layout *is* householder-major, needs a custom per-householder
  shard loader (`nemotron_shortcut/nvidia/gdp.py:204-232`).

**Patch.**

| file | change |
|---|---|
| `kernels/gdp/gdp_kernels.metal` | recurrence index → `kv = (t*H + h)*NH + j`. k, v and beta now read **native** `[T, H, NH, ·]`, which is exactly the conv-output and gates-output order, so they are consumed in place with no transpose kernel. Header layout comment updated. `gdp_gates` is elementwise and unchanged (comment only). |
| `kernels/gdp/gdp_ref.py` | `split_qkv` / new `split_beta` parse native (h n d) / (h n) into the reference's internal `[T, NH, H, ·]` math convention. New `to_native` helper. `layout="nhd"` is kept only to reproduce the superseded reading in negative controls. Docstrings updated. |
| `tests/test_gdp.py` | `m_rec` converts ref-convention arrays to native before upload. `metal_core` feeds conv/gates outputs to the recurrence **as-is** (`native=True`). The negative control now targets the old (n h d) reading. A new pipeline negative control runs `gdp_core(layout="nhd")`. |

**New tests.**
1. **Ref selftest 10, "native channel order".** Labels every wk/wv/w_beta channel with the
   (head, step, dim) that the ML5 `view` assigns it. The labels are written as explicit loops,
   independent of the reshape code. It asserts that `split_qkv`/`split_beta` place each label at
   `[t, j, h, d]` and that the old reading differs.
2. **Pipeline negative control.** Metal conv → gates → recurrence → gate vs. `gdp_core(layout="nhd")`
   gives 1.32e+00 rel (must exceed 1e-2).
3. **Mutation check (run manually, not committed).** Reverting just the kernel index line makes
   11/36 checks fail: recurrence o rel 1.13, pipeline 1.34, and both negative controls collapse to
   ~1e-6. The tests therefore pin the layout.

**Numerical impact.** The old reading pairs keys and values with the wrong (head, step). On
synthetic data that is about 116-132% relative error, so it would have broken every GDP layer.

### G2: decay applied before or after the 3 delta steps → **AGREE**

**Ours.** `gdp_kernels.metal:54-56` (`s *= alpha` before the `j` loop) and `gdp_ref.py`
`gdp_recurrence(decay_position="pre")`.

**Reference.**
- `mistral_large5/nvidia/gdp.py:132-140` (`_expand_householder_updates`):
  > "Only the first step applies the token's decay: the others get a zero log-decay … Only the
  > last step reads the state with q."
  ```python
  expanded_q[:, -1] = q
  expanded_g[:, 0] = g
  ```
- The GDN kernel applies `S ← exp(g)·S` then the delta update at each step. With `g` on step 0
  only, that is decay → 3 steps → read. The prose at `gdp.py:169-170` agrees: "each token applies
  its decay, then its num_householder delta-rule updates, then reads the state with q."
- Independent confirmation in `nemotron_shortcut/nvidia/gdp_recur.py:10-14`:
  ```
  S = alpha_t * S
  for j < num_householder: ... S += sigmoid(b_tj) (v_tj - u) (x) kq
  out_t = S (q_t * rsqrt(|q_t|^2 + 1e-6) * scale)
  ```
  The CUDA body does the same at `gdp_recur.py:221-226`, where the alpha multiply comes before
  the `for (int j = 0; j < NHH; ++j)` loop at 228-257.

### G3: o_norm per head (64) vs global (1536) → **AGREE**

**Ours.** `gdp_ref.output_gate(group=DV)` and `gdp_out_gate` with G = 64 (default).

**Reference.**
- `mistral_large5/nvidia/gdp.py:792-798`:
  ```python
  self.o_norm = RMSNormGated(self.output_dim // tp_size, eps=config.rms_norm_eps,
                             group_size=self.head_v_dim, norm_before_gate=False, activation="silu")
  ```
- `head_v_dim` = 64. `gdp.py:815-819` (JIT warmup) restates it: "one group of head_v_dim per
  local value head".
- `nemotron_shortcut/nvidia/gdp.py:484-489` uses `group_size=self.value_dim // self.num_groups`,
  which is also 64.

### G4: output gate before or after the norm → **AGREE**

**Ours.** `y = RMSNorm_64(o · silu(z)) · w` (mamba2, `norm_before_gate=False`).

**Reference.**
- `vllm/model_executor/layers/layernorm.py:375-391` (`RMSNormGated.forward_static`):
  ```python
  if z is not None and not norm_before_gate:
      x = x * act_fn(z)
  ... x_group * torch.rsqrt(variance + epsilon) ... * weight
  if z is not None and norm_before_gate:
      out = out * act_fn(z)
  ```
  The docstring (`:324-325`) says: "If False and z is provided: out = norm(x * silu(z))".
- ML5 calls it with `gate` = the `wo_gate` rows (`gdp.py:1536-1542,1572`):
  `self.o_proj(self.o_norm(output, gate))`.
- `configs/mistral.py:556-564` hard-requires `gdp["output_gate"] == "mamba2"`.

### Other GDP assumptions confirmed in passing (no change)

| A# | ours | reference | status |
|---|---|---|---|
| A3 conv | depthwise k4 + SiLU, no bias, separate q/k/v convs | `causal_conv1d_fn(..., None, activation="silu")` (`gdp.py:1417-1437`); `q/k/v_conv1d` stacked (`model.py:1176-1178`) | agree |
| A5 decay | `g = -exp(A_log)·softplus(a + dt_bias)` | `compute_log_decay` (`gdp.py:672-681`) | agree; see note on lower bound |
| A6 beta | `sigmoid`, no ×2 | `beta_logits.float().sigmoid()` (`gdp.py:930-936`) | agree |
| A7 q/k norm | L2 per head, eps 1e-6, q·DK^-½ | `use_qk_l2norm_in_kernel=True` (`gdp.py:200,351,509`), `scale=q.shape[-1]**-0.5` (`gdp.py:344`), `rsqrt(|x|²+1e-6)` (`gdp_recur.py:13-14,189`) | agree |
| A11 state | `[H, DK, DV]`, `o = Sᵀq` | `[heads, value_dim, key_dim]` (`gdp.py:883-887`), `o = S q` | same math, transposed storage |

**Notes the reference leaves to config (not verdicts).**
- **Decay lower bound.** `compute_log_decay` clamps `g ≥ lower_bound` when `gdp.decay.lower_bound`
  (or `gdp.decay_lower_bound`) is set (`gdp.py:679-680`, `configs/mistral.py:552-555,572`). Ours
  assumes `null`, per REPORT-gdp A5. If the real `params.json` has a number, add
  `g = max(g, lb)` in `gdp_gates`. I did not open `params.json`.
- **o_norm eps.** It is `config.rms_norm_eps`, the model-wide `norm_eps` (`gdp.py:794`), not a
  GDP-specific constant. Ours hard-codes 1e-5. Make it follow `params.norm_eps` at integration.
- **Softplus.** torch's `F.softplus` has threshold 20. Ours is the exact stable form, and the
  difference is < 1e-9 relative (REPORT-gdp A10).

## Router

All router citations are in `vllm/models/mistral/mistral_large5/nvidia/moe.py` unless another
path is given.

### R1: bias placement → **AGREE**

**Ours.** `sel_i = sigmoid(logit_i) + router_biases[i]`, used for selection only
(`src/core/router.cpp`, `BiasSpace::Score`).

**Reference.**
- The fused kernel, `moe.py:74`: `keys = logits + bias if BIAS_ON_LOGITS else tl.sigmoid(logits) + bias`.
- The torch path, `moe.py:179-186`: `scores = torch.sigmoid(logits)`,
  `keys = logits + bias if bias_space == "logit" else scores + bias`, then `torch.topk(keys, k)`.
- The config default is `router_bias_space = "score"` (`configs/mistral.py:588`).
- Our `BiasSpace::Logit` A/B switch uses `sigmoid(logit + b)` where the reference uses
  `logit + b`. Both rank the same way, because sigmoid is monotone.

### R2: mixing weights → **AGREE**

**Ours.** `w_i = s_i / Σ_topk s_j`, from the unbiased sigmoid.

**Reference.**
- `moe.py:94-96`: `weights = tl.load(row_ptr + topk_ids); weights = tl.sigmoid(weights); weights = weights / tl.sum(weights) * routed_scale`.
- `moe.py:187-188`: `topk_weights = scores.gather(1, topk_ids); topk_weights / topk_weights.sum(-1) * routed_scale`.
- `renorm_strategy = NORMALIZED_SIGMOID` → `scoring_func="sigmoid"`, `norm_topk_prob=True`
  (`configs/mistral.py:589-596`).
- `assert renormalize` (`moe.py:167`).

**Also confirmed.**
- **Router logits are fp32.** `GateLinear(..., out_dtype=torch.float32, force_fp32_compute=True)`
  (`moe.py:307-313`), and `sigmoid_bias_topk` asserts fp32 logits and bias (`moe.py:116-118`).
  So our `router_logits` f32 path → `select_experts_f32` is the faithful one. The BF16-row
  `select_experts` is an approximation, valid away from near-ties (REPORT-router gap 3 is now
  settled: **no** BF16 rounding before the sigmoid).
- **Tie-break.** `packed = (ordered_key << 32) | (BLOCK_E - 1 - col)` (`moe.py:78`), so on equal
  keys the **lower expert id wins**. This matches ours.

### R3: shared-expert weight → **AGREE**

**Ours.** `RouteResult::shared_weight = 1`, always on, ungated.

**Reference.**
- `MistralLatentMoE.forward` returns `(routed_output, shared_output)` with
  `shared_output = self.shared_experts(ffn_input)` (`moe.py:452-453`).
- The decoder layer sums them unscaled: `update = update + extra_update`
  (`mistral_large5/nvidia/model.py:664-667,676-677`).
- There is no shared gate tensor. `shared_experts` is a plain `ClampedReLU2FeedForward` of width
  `moe_intermediate_size * n_shared_experts` (`moe.py:374-381`).

### R4: `routed_scale` placement → **AGREE (equivalent); combine contract corrected**

**Ours.** The weights sum to 1, and `routed_scale` is returned for the combine.

**Reference.**
- The scale is folded into the top-k weights inside the router (`moe.py:96,188`, `* routed_scale`).
- It is applied exactly once: `routed_scale_mode=RoutedScaleMode.ROUTER` (`moe.py:367`), where
  `ROUTER` means "the scale is passed to the router … folds it into the top-k weights", not the
  runner (`vllm/model_executor/layers/fused_moe/config.py:111-119`).

**What the reference adds, and what `REPORT-router.md` / `router.hpp` had wrong.**
The combine is a **latent** MoE, not `shared(h) + routed_scale·Σ wᵢEᵢ(h)`
(`moe.py:440-453`, `model.py:415-444,640-659`):

```
u      = shortcut_moe_pre_norm( shortcut wide-residual read of the block input )   model.py:436-443, :250
logits = gate(u)                                     router input = shortcut, NOT the FFN input
r      = Σ_topk (routed_scale · wᵢ) · Eᵢ( routed_expert_down_proj(u) )            experts in latent dim
routed = routed_expert_up_proj( routed_expert_norm(r) )                            RMSNorm over latent
shared = shared_experts( ffn_norm(ffn wide-residual read) )                        model.py:563-588
update = shared + routed
```

Consequences:
- Multiplying the weights by `routed_scale` is identical to multiplying `r` by it, so our split
  is fine **provided the combine applies it to the latent sum before `routed_expert_norm`**.
- Because an RMSNorm follows, `routed_scale` only acts through the norm's eps.
- Applying it after the up-projection, as the old doc formula implied, would scale the routed
  branch by 3.16 and be wrong.

**Patch (documentation and contract only; no behaviour change).**
- `src/core/router.hpp`: the header formula is replaced with the reference combine, and the
  `RouteResult::routed_scale` / `shared_weight` comments are made precise.
- `tests/router_oracle.py`: the docstring is aligned.

The combine itself is not implemented anywhere in our tree yet, so no code path changes.
REPORT-router "Shortcut MoE does not affect router math" (§1.6) holds for the selection math.
But it understated the wiring: **the router and the routed down-projection read the shortcut
(the block input), while the shared expert reads the post-mixer FFN input.**

### Minor router divergence observed (outside the open questions; not patched)

- **NaN keys.** The reference maps NaN keys to +inf, so they are *selected first*
  (`moe.py:75`; `torch.topk` behaves the same). Ours sorts NaN last. This only matters on
  already-corrupt activations, and I kept ours as the safer behaviour.
- **All selected sigmoids underflow to 0.** The reference divides 0/0 (NaN). Ours falls back to
  uniform 1/k. This needs a logit below about -88 on all 10 experts, so it is likewise
  pathological.

Neither divergence can occur on finite, in-range logits, so the verdicts above stand.

## Test results (verbatim summary lines)

`make venv` was run in this worktree; `.venv/` is worktree-local and gitignored.

- **Baseline before any change.** `make test-gdp` → `34/34 checks passed`. `make test-router` →
  `17/17 tests passed, 188 checks, 0 failed checks`.
- **After the patches.** `make test-gdp` → **`36/36 checks passed`**. That is 10 reference
  selftests (was 9, plus the channel-order labels) and 26 Metal checks (was 25, plus the pipeline
  negative control). Selected lines:

```
[PASS] ref: native channel order (h n d) for wk/wv, (h n) for w_beta [crosscheck Q1]: every channel lands at its reference (head, step, dim); old (n h d) reading differs
[PASS] recurrence T=256 H=24 NH=3 fp32, CPS=2: o max|d|/max|ref|=4.65e-07 (elem 2.1e-05); S_T max|d|/max|ref|=5.12e-07 (elem 2.2e-05)
[PASS] negative controls: decay-after-steps and old (n h d) channel reading are detected: vs decay-post 3.25e-01, vs (n h d) reading 1.16e+00 (must exceed 1e-02)
[PASS] full pipeline T=64 (conv->gates->recurrence->mamba2 gate) vs gdp_core: y max|d|/max|ref|=1.91e-06 (elem 1.6e-04)
[PASS] pipeline negative control: old (n h d)/(n h) channel reading is detected: vs gdp_core(layout='nhd') 1.32e+00 (must exceed 1e-02)
[PASS] pipeline prefill(48)+4x decode(1)+prefill(12) == reference one-shot: y max|d|/max|ref|=1.91e-06 (elem 1.6e-04)
36/36 checks passed
```

  The pipeline error moved from 1.32e-6 to 1.91e-6 because a different channel→(head, step)
  routing reorders fp32 sums. It is still 50x under the 1e-4 tolerance. Recurrence timings are
  unchanged within noise; the index arithmetic is the same cost.
- **After the patches.** `make -B test-router` → **`17/17 tests passed, 188 checks, 0 failed checks`**.
  This is a rebuild after the header change; the code is unchanged.

## What the reference leaves open or ambiguous for us

1. **`params.json` values.** `gdp.decay.lower_bound`, `norm_eps` (which o_norm uses) and
   `routed_scale` are config values the reference reads at load. They are not in the source. I
   did not open `params.json`. Check them at integration.
2. **CUDA-only kernels.** The fast paths (cuDNN GDP, FlashInfer CAKE, `gdp_recur.py` NVRTC) are
   not inspectable as Python math. The settled op order comes from the vendored FLA path
   (`_expand_householder_updates` + `chunk_gated_delta_rule` / `fused_recurrent_gated_delta_rule`)
   and the readable `gdp_recur.py` CUDA body. They agree with each other, so I treat that order as
   authoritative.
3. **Layer census (REPORT-gdp §6.7).** Not in scope. Pointer: ML5 maps checkpoint layer indices
   through `blocks_of_sublayers(hybrid_layer_pattern)` / `map_ml5_weight_name(name,
   sublayer_blocks)` (`model.py:276`, `:1196`) and `parse_hybrid_layer_pattern`
   (`configs/mistral.py:536-545`). The "missing" indices are very likely sublayer-pattern
   numbering, not absent layers.

## Files changed

- `kernels/gdp/gdp_kernels.metal`: recurrence k/v/beta index is now head-major; layout comments.
- `kernels/gdp/gdp_ref.py`: `split_qkv(layout=)`, `split_beta`, `to_native`,
  `gdp_gates`/`gdp_core(layout=)`, docstrings, selftest 10.
- `tests/test_gdp.py`: `m_rec`/`m_gates` native handling, in-place pipeline, updated and new
  negative controls.
- `src/core/router.hpp`, `tests/router_oracle.py`: documentation of the combine contract only.
- `REPORT-crosscheck.md`: this file.

`REPORT-gdp.md` and `REPORT-router.md` were left as historical records. This report supersedes
their A2 row and the combine formula.
