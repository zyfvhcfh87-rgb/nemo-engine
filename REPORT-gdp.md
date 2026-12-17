# GDP linear-attention layer — report

Branch `gdp-attn`. This is the GDP workstream report. It is named `REPORT-gdp.md` to
follow the repo's one-report-per-workstream convention, since root `REPORT.md` is
the MXFP4 report.

| File | What |
|---|---|
| `kernels/gdp/gdp_ref.py` | numpy reference (fp64): causal conv k4 + SiLU, gates, naive per-token Gated DeltaProduct recurrence, mamba2 output gate, full-layer function, synthetic generators, 9 property self-tests |
| `kernels/gdp/gdp_kernels.metal` | `gdp_conv_silu`, `gdp_gates`, `gdp_recurrence_{f32_c1,f32_c2,f32_c4,bf16_c2}`, `gdp_out_gate` |
| `kernels/gdp/harness/gdp_harness.mm` | generic Objective-C++ single-kernel Metal harness (file buffers in/out, timing JSON) |
| `kernels/gdp/Makefile` | `make` (harness), `make metallib`, `make ref`, `make test` |
| `tests/test_gdp.py` | Metal vs numpy, property checks on both implementations, negative controls, timing |
| root `Makefile` | new `test-gdp` target |

Run: `make test-gdp`, or `.venv/bin/python tests/test_gdp.py`. Result: **34/34 checks
pass**. That is 9 reference property tests and 25 Metal checks.

## Constraint compliance

- **No weights were loaded.** I did not open, mmap or read any `.bin` or safetensors file.
  Every test tensor is synthetic numpy.
- **Metadata only.** I read `weights/manifest.json` once, from the main checkout and read-only,
  to get the GDP key names, shapes and dtypes. The task allowed this, and the tests don't
  depend on it.
- **One buffer exceeds "a few MB".** The required len-256, 24-head, NH=3 recurrence test
  needs k at `256 x 9216 x 4 B = 9.4 MB` (fp32). The whole test peaks well under 200 MB RSS.
  Every other buffer is at most 4.3 MB.
- Nothing was written outside the worktree. Nothing was pushed. The venv is
  worktree-local (`.venv/`, gitignored, numpy only).
- **Offline Metal compile untested.** The Metal Toolchain is still not installed, so
  `make metallib` fails the same way as in the MXFP4 workstream. All results come from
  runtime compilation (`newLibraryWithSource`, `MTLMathModeSafe`). The offline
  `.metallib` path is wired up but has not been run.

## 1. What the tensor shapes say

From the manifest (layer 0; all 32 GDP layers carry the same set, all BF16):

| tensor | shape | reading |
|---|---|---|
| `wq` | [3072, 3072] | q: 24 heads x 128 |
| `wk` | **[9216, 3072]** | **3** x 24 x 128 → one key per Householder step |
| `wv` | **[4608, 3072]** | **3** x 24 x 64 → one value per Householder step |
| `w_beta` | **[72, 3072]** | **3** x 24 → one beta per (step, head) |
| `w_decay` | [24, 3072] | one scalar decay logit per head (Mamba-2 style, not per-channel GLA/KDA) |
| `decay.A_log`, `decay.dt_bias` | [24], [24] | Mamba-2 / Gated DeltaNet decay parameterisation |
| `q_conv1d` / `k_conv1d` / `v_conv1d` | [3072,4] / [9216,4] / [4608,4] | depthwise short conv, kernel 4, over every projected channel (all 3 keys/values) |
| `wo_gate` | [1536, 3072] | output gate z, one per value channel |
| `o_norm.weight` | [1536] | per-channel norm weight over all 24x64 value channels |
| `wo` | [3072, 1536] | output projection |

The decisive fact is that **`num_householder = 3` matches the 3x multiplicity of wk, wv and
w_beta exactly.** That makes this Gated DeltaProduct: each token takes 3 delta-rule steps,
and each step is one generalised Householder transform. I could therefore place the
Householder piece; it is not a gap.

Things the manifest shows are absent: no conv bias, no Mamba-2 `D` skip, no `dt` clamp
tensors, no separate q/k norm weights. Also, the GDP projections have no
`qscale_weight` (DSA layer 5 has them), so GDP projections look plain BF16, not fp8.

## 2. The recurrence implemented

For one sequence, per GDP layer, with H=24, DK=128, DV=64, NH=3:

```
qp = wq x_t   kp = wk x_t   vp = wv x_t   bp = w_beta x_t   ap = w_decay x_t   z = wo_gate x_t

q, k, v = silu(causal_dwconv4(qp)), silu(causal_dwconv4(kp)), silu(causal_dwconv4(vp))   [A3]
    causal_dwconv4: y[t,c] = sum_{i=0..3} w[c,i] * x[t-3+i, c],  x[<0] from conv state (zeros at start)
q -> [H,DK];  k -> [NH,H,DK];  v -> [NH,H,DV];  channel order (n h d)                      [A2]

beta_{j,h} = sigmoid(bp_{j,h})                     (x2 if allow_neg_eigval)               [A6]
g_h        = -exp(A_log_h) * softplus(ap_h + dt_bias_h)      alpha_h = exp(g_h) in (0,1]  [A5]
q <- l2norm(q) * DK^-1/2;   k <- l2norm(k)          (per head, eps 1e-6)                  [A7]

per head h, state S in R^{DK x DV} (fp32):
    S <- alpha_t * S                                      decay once per token, BEFORE the steps [A4]
    for j = 1..NH:  S <- S + beta_j k_j (v_j - S^T k_j)^T  = (I - beta_j k_j k_j^T) S + beta_j k_j v_j^T
    o_t = S^T q_t                                                                              [A11]

closed form: S_t = alpha_t * P_3 P_2 P_1 S_{t-1} + (P_3 P_2 b_1 k_1 v_1^T + P_3 b_2 k_2 v_2^T + b_3 k_3 v_3^T),
             P_j = I - beta_j k_j k_j^T   (generalised Householder; ||P_j||_2 <= 1 for beta in [0,2])

y = RMSNorm_G(o * silu(z)) * o_norm.weight,  G = 64 (per head), eps 1e-5                [A8, A9]
out = wo y
```

### Citations

I could not re-open these sources in this session because WebFetch was denied for
GitHub and arXiv. The summaries below are from memory. **Check the arXiv IDs and the
FLA layout details (A2, A4) before relying on them.**

- **[DP]** Siems, Carstensen, Zela, Hutter, Pontil, Grazzi. *DeltaProduct: Improving
  State-Tracking in Linear RNNs via Householder Products*, arXiv:2502.10297 (2025).
  - Defines n_h delta-rule steps per token, so the per-token transition is a product of
    n_h generalised Householder matrices.
  - Defines Gated DeltaProduct, which adds a Gated-DeltaNet-style scalar forget gate.
- **[GDN]** Yang, Kautz, Hatamizadeh. *Gated Delta Networks: Improving Mamba2 with Delta
  Rule*, arXiv:2412.06464 (ICLR 2025).
  - Recurrence: `S_t = alpha_t (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T`.
  - Gate: `g = -exp(A_log) * softplus(a + dt_bias)`, i.e. the Mamba-2 parameterisation.
  - Short conv + SiLU on q/k/v, L2-normalised q/k, gated RMSNorm on the output.
- **[M2]** Dao, Gu. *Transformers are SSMs* (Mamba-2), arXiv:2405.21060 (2024). Sources:
  - `A_log` / `dt_bias` / softplus(dt).
  - The depthwise causal conv (`d_conv=4`) + SiLU.
  - `RMSNormGated(norm_before_gate=False)`, i.e. `rmsnorm(x * silu(z)) * w`, with
    `group_size = d_ssm / ngroups`.
- **[DR]** Yang, Wang, Zhang, Shen, Kim. *Parallelizing Linear Transformers with the Delta
  Rule over Sequence Length*, arXiv:2406.06484 (2024). Covers the delta rule in
  `S - beta k (k^T S - v^T)` form and the chunkwise WY/UT parallel algorithm, which is a
  future prefill path here.
- **[NEG]** Grazzi, Siems, Zela, Franke, Hutter, Pontil. *Unlocking State-Tracking in
  Linear RNNs Through Negative Eigenvalues*, arXiv:2411.12537 (2024). Source of
  `beta in (0,2)`, the `allow_neg_eigval` option.
- **[FLA]** flash-linear-attention (`fla/layers/gated_deltaproduct.py`,
  `gated_deltanet.py`). This is the public reference implementation of GDN and Gated
  DeltaProduct. As I recall it:
  - k/v/beta are rearranged `t (n h d) -> (t n) h d`, i.e. interleaved into an NH-times
    longer stream.
  - The gate sits only on the first sub-step of each token.
  - Output is read at the last sub-step.
  - `use_qk_l2norm` and `ShortConvolution(activation='silu')` are on by default.
  - The output uses `FusedRMSNormGated`.

### Assumptions (ranked by integration risk)

| # | assumption | basis | confidence | if wrong |
|---|---|---|---|---|
| A2 | k/v channel order is **(n h d)** and beta order is **(n h)**, i.e. Householder-major | FLA rearrange (memory) | medium | wrong head/step pairing. The negative control shows (h n d) differs by 118% rel |
| A4 | decay applied **once per token, before** the NH steps. Equivalent to FLA gating the first sub-step of the interleaved stream | [DP], [GDN] with NH=1, FLA (memory) | medium | decay-after differs by 33% rel (negative control) |
| A9 | o_norm RMS group **G = 64** (per head). The [1536] weight gives per-channel weights but doesn't fix the group. Mamba-2 uses `group_size = d_ssm/ngroups`, and the natural ngroups here is the 24 qk heads | [M2] analogy | low-medium | use G = 1536 (also implemented and tested) |
| A8 | "mamba2" gate = **gate before norm**: `RMSNorm(o*silu(z))*w`. GDN/FLA uses `RMSNorm(o)*w*silu(z)` instead | [M2] `norm_before_gate=False` default | medium | flip `norm_before_gate` (implemented and tested) |
| A6 | beta = sigmoid, **no** negative eigenvalues (beta in (0,1)) | GDN default; params.json has no flag | medium | set `neg_eig=1` in `gdp_gates`. The recurrence kernel is unchanged and the bound proof covers beta in [0,2] |
| A7 | q, k L2-normalised per head (eps 1e-6), q scaled by 128^-1/2, no learned q/k norm weights (none in manifest) | [GDN], FLA defaults | medium-high | `l2norm` / `scale` are kernel params |
| A3 | separate causal depthwise convs on q, k, v, kernel 4, **SiLU** after, no bias, `w[:,3]` on the current token, conv state = previous 3 raw inputs | [M2], [GDN], tensor shapes | high (shape); medium (SiLU) | drop the SiLU (one line) |
| A5 | `g = -exp(A_log) softplus(w_decay x + dt_bias)`, scalar per head, no lower bound | tensor names match FLA GDN exactly; `lower_bound: null` | high | — |
| A1 | GDP = Gated DeltaProduct with NH = num_householder = 3 delta steps per token | name + 3x shapes | high | — |
| A10 | eps: RMSNorm 1e-5, L2 1e-6. Stable softplus (no torch threshold-20 shortcut, difference < 1e-9 rel) | library defaults | low impact | constants |
| A11 | state layout [H, DK, DV], `o = S^T q` (FLA [B,H,K,V] convention) | convention | n/a | transpose |
| A12 | no `D` skip term, no conv bias, no o_norm bias | absent from manifest | high | — |

**Open question to settle first:** whether Mistral's GDP matches A2/A4/A8/A9. These are
the only choices that change outputs and aren't pinned by the tensor shapes. The
cheapest oracle is the reference implementation (`mistral/Mistral5-NemoChonk-Preview`)
or llama.cpp PR #35027 once it merges. Compare one layer's output on a short prompt
against `gdp_ref.gdp_layer` with real weights. That check needs the weights, so it is
out of scope here.

## 3. Metal kernel design

The recurrence is `gdp_recurrence_<in>_c<CPS>`.

- **Column independence.** Given (alpha, k_j, beta_j, v_{j,c}), each of the DV=64 columns
  of S evolves on its own: `s_c <- alpha s_c; s_c += k * beta (v_c - k.s_c)`. So one
  SIMD-group owns CPS columns of one head.
- **Register-resident state.** Each lane holds DK/32 = 4 rows x CPS columns of S in
  registers for the whole chunk. Every `k^T S` / `q^T S` is a `simd_sum`. There is no
  threadgroup memory and no barrier.
- **Grid.** `(64/(CPS*SG), 24)` threadgroups of `32*SG` threads.
- **Memory traffic.** S (fp32, [24,128,64] = 786 KB) is read once at chunk start and
  written once at chunk end, so chunking and decode carry state through device memory
  exactly. The 4x64-chunk result equals one-shot **bitwise**.
- **In-kernel normalisation.** L2 norms of q and k are computed in-kernel, also via
  `simd_sum`.
- **Accumulation.** fp32 everywhere, with `fma`.
- **bf16 inputs.** The `bf16` variant reads q/k/v as `bfloat` and keeps the state fp32.

Other kernels:

- **`gdp_conv_silu`:** one thread per channel walks the chunk with a 3-register window
  and writes the updated conv state [3, C]. One dispatch covers q|k|v concatenated
  (C = 16896).
- **`gdp_gates`:** elementwise; stable sigmoid/softplus.
- **`gdp_out_gate`:** one threadgroup per (token, group). Uses simd_sum plus a
  threadgroup reduction, so G = 64 and G = 1536 both work, as do both gate orders.

## 4. Test output (verbatim, `.venv/bin/python tests/test_gdp.py`)

```
== reference property selftests (numpy, fp64) ==
[PASS] ref: zero-decay NH=1 == plain delta rule: max rel diff 2.98e-15
[PASS] ref: zero-decay NH=3 == delta rule on interleaved 3T stream: max rel diff 5.44e-15
[PASS] ref: token update == alpha*prod_j(I-b_j k_j k_j^T) S + B (Householder product): max rel diff 1.66e-15; head0 ||A||_2=1.000000, #eig!=1: 3 (<= NH=3)
[PASS] ref: bounded state (decay, T=256): max ||S_col||/bound = 0.979, ||S||_F final 91.66, max late/early norm 1.02
[PASS] ref: bounded state (no decay, T=256): max ||S_col||/bound = 0.993, ||S||_F final 283.28
[PASS] ref: conv causality (out[<=t0] independent of in[>t0]): identical up to t0=17; future still changes later outputs (max 833.0)
[PASS] ref: conv chunked (13+27) with carried state == one-shot: max diff 0.0e+00
[PASS] ref: full-layer causality (d_model=16 synthetic): identical up to t0=17, diff after 3.01e+00
[PASS] ref: full-layer prefill(5)+decode(1)+prefill(26) == one-shot: rel 4.7e-16
offline compile (xcrun -sdk macosx metal): UNAVAILABLE -> error: error: cannot execute tool 'metal' due to missing Metal Toolchain; use: xcodebuild -downloadComponent MetalToolchain
  using runtime compile of gdp_kernels.metal (newLibraryWithSource, MathModeSafe)

== Metal vs reference ==
[PASS] conv k4+SiLU T=64 C=16896 (q|k|v), carried-in state: y max|d|/max|ref|=1.33e-07 (elem 2.5e-06); state max|d|/max|ref|=0.00e+00 (elem 0.0e+00)
[PASS] conv k4+SiLU T=256 C=3072: y max|d|/max|ref|=1.30e-07 (elem 1.5e-06)
[PASS] Metal conv 4x64 chunks with carried state == one-shot T=256 (bitwise): exact
[PASS] Metal conv causality: out[<=t0] bitwise unchanged when in[>t0] changes: t0=100, T=256, later outputs moved by up to 365.6
[PASS] gates T=256 (beta=sigmoid, g=-exp(A_log)softplus(a+dt_bias)) incl. |logit| up to 88: beta max|d|/max|ref|=9.47e-08 (elem 3.7e-07); g max|d|/max|ref|=6.58e-08 (elem 2.9e-07)
[PASS] gates T=256 (beta=sigmoid x2, g=-exp(A_log)softplus(a+dt_bias)) incl. |logit| up to 88: beta max|d|/max|ref|=9.47e-08 (elem 3.7e-07); g max|d|/max|ref|=6.58e-08 (elem 2.9e-07)
[PASS] recurrence T=64 H=24 NH=3 fp32, CPS=1: o max|d|/max|ref|=3.20e-07 (elem 2.0e-05); S_T max|d|/max|ref|=4.91e-07 (elem 3.4e-05)
[PASS] recurrence T=64 H=24 NH=3 fp32, CPS=2: o max|d|/max|ref|=3.20e-07 (elem 2.0e-05); S_T max|d|/max|ref|=4.91e-07 (elem 3.4e-05)
[PASS] recurrence T=64 H=24 NH=3 fp32, CPS=4: o max|d|/max|ref|=3.20e-07 (elem 2.0e-05); S_T max|d|/max|ref|=4.91e-07 (elem 3.4e-05)
[PASS] recurrence T=256 H=24 NH=3 fp32, CPS=2: o max|d|/max|ref|=4.65e-07 (elem 2.1e-05); S_T max|d|/max|ref|=5.12e-07 (elem 2.2e-05)
[PASS] Metal recurrence 4x64 chunks == one-shot T=256 (bitwise): exact
[PASS] zero-decay (g=0) NH=1 Metal == plain delta rule (matrix form): o max|d|/max|ref|=1.82e-07 (elem 1.2e-05); S max|d|/max|ref|=3.07e-07 (elem 1.1e-05)
[PASS] zero-decay (g=0) NH=3 Metal == delta rule over interleaved 3T stream: o max|d|/max|ref|=2.55e-07 (elem 2.5e-05); S max|d|/max|ref|=4.45e-07 (elem 3.5e-05)
[PASS] Metal recurrence causality: o[<=t0] bitwise unchanged when q/k/v/beta/g[>t0] change: t0=31, T=64
[PASS] Metal state bounded (decay, T=256): ||S[:,:,c]|| <= B_T: max ||S_col||/B_T = 0.579, ||S||_F = 84.6
[PASS] Metal state bounded (no decay, T=256): ||S[:,:,c]|| <= B_T: max ||S_col||/B_T = 0.028, ||S||_F = 284.9
[PASS] recurrence T=64 bf16 q/k/v, fp32 state: o max|d|/max|ref|=4.79e-07 (elem 2.5e-05); S_T max|d|/max|ref|=6.48e-07 (elem 2.5e-05)
[PASS] negative controls: decay-after-steps and (h n d) channel layout are detected: vs decay-post 3.25e-01, vs (h n d) layout 1.18e+00 (must exceed 1e-02)
[PASS] out gate T=256 G=64 RMSNorm(o*silu(z))*w [mamba2]: y max|d|/max|ref|=1.21e-07 (elem 3.7e-07)
[PASS] out gate T=256 G=64 RMSNorm(o)*w*silu(z): y max|d|/max|ref|=9.02e-08 (elem 3.4e-07)
[PASS] out gate T=256 G=1536 RMSNorm(o*silu(z))*w [mamba2]: y max|d|/max|ref|=1.05e-07 (elem 3.4e-07)
[PASS] out gate T=256 G=1536 RMSNorm(o)*w*silu(z): y max|d|/max|ref|=9.73e-08 (elem 3.3e-07)
[PASS] full pipeline T=64 (conv->gates->recurrence->mamba2 gate) vs gdp_core: y max|d|/max|ref|=1.32e-06 (elem 6.2e-05)
[PASS] pipeline prefill(48)+4x decode(1)+prefill(12) == reference one-shot: y max|d|/max|ref|=1.32e-06 (elem 6.2e-05)
[PASS] pipeline causality on Metal: y[<=t0] bitwise unchanged when all inputs[>t0] change: t0=40

Timings (GPU time from MTLCommandBuffer GPUStart/EndTime, synthetic data, cache-warm; 'batched' = back-to-back dispatches in one command buffer):
  kernel                                T  cb median us  batched us  us/token    GB/s
  gdp_recurrence_f32_c1 sg=4            1         32.54       28.22    28.218    58.4
  gdp_recurrence_f32_c2 sg=4            1         26.50       20.59    20.592    80.0
  gdp_recurrence_f32_c4 sg=4            1         26.75       19.33    19.330    85.2
  gdp_recurrence_f32_c1 sg=4           64        274.75      163.37     2.553    38.7
  gdp_recurrence_f32_c2 sg=4           64        114.88       82.66     1.292    76.4
  gdp_recurrence_f32_c4 sg=4           64        121.17       86.72     1.355    72.8
  gdp_recurrence_f32_c2 sg=2           64        116.25       82.67     1.292    76.4
  gdp_recurrence_bf16_c2 sg=4          64        112.62       81.59     1.275    50.9
  gdp_recurrence_f32_c1 sg=4          256        499.25      495.84     1.937    41.4
  gdp_recurrence_f32_c2 sg=4          256        444.04      442.66     1.729    46.4
  gdp_recurrence_f32_c4 sg=4          256        468.04      465.24     1.817    44.2
  gdp_conv_silu C=16896                 1          2.88        1.41     1.409   575.7
  gdp_gates                             1          5.79        2.80     2.796     0.3
  gdp_out_gate G=64                     1          3.50        1.64     1.638    15.0
  gdp_out_gate G=1536                   1          8.96        4.25     4.246     5.8
  gdp_conv_silu C=16896                64         18.12       16.97     0.265   549.6
  gdp_gates                            64          2.96        1.45     0.023    34.1
  gdp_out_gate G=64                    64          5.00        3.40     0.053   348.4
  gdp_out_gate G=1536                  64          6.88        3.99     0.062   297.0
  device: Apple M5 Max, compile: runtime-source

34/34 checks passed
```

What each group checks:

- **Reference properties.**
  - The zero-decay limit equals an *independently written* matrix-form delta rule:
    exactly for NH=1, and for NH=3 via the interleaved 3T stream.
  - A single token equals the closed Householder-product form `alpha*P3P2P1 S + B`.
    Head 0 has `||P3P2P1||_2 = 1` with exactly 3 non-unit eigenvalues.
  - State stays under a rigorous per-column bound
    `B_t = alpha_t B_{t-1} + sum_j beta_j |v_j|`, which holds because `||P_j||_2 <= 1`.
    With decay the state norm plateaus (late/early ratio 1.02).
  - Conv and full-layer causality hold, and chunked/decode runs equal one-shot.
- **Metal.**
  - Every kernel matches the reference with max error/max|ref| <= 1.4e-6 against the
    1e-4 threshold. The recurrence alone is <= 6.5e-7, at T=64 and T=256 with all 24
    heads and NH=3.
  - The zero-decay and bounded-state properties hold on the Metal output.
  - Causality is bitwise: outputs at t <= t0 are identical when every input after t0 is
    replaced.
  - Chunked runs equal one-shot bitwise.
  - The full pipeline (conv → gates → recurrence → gate) matches in a prefill(48) +
    4x decode(1) + prefill(12) schedule.
- **Negative controls.** Two plausible wrong variants, decay after the steps and (h n d)
  layout, are detected at 3e-1 and 1.2e0. So the 1e-4 comparison does discriminate.

## 5. Timings (Apple M5 Max, runtime-compiled, synthetic, cache-warm)

From the run above. "us/token" is the batched time divided by T.

- **Recurrence, prefill (sequential).** CPS=2 is the best variant at 1.29 us/token
  (T=64) and 1.73 us/token (T=256), per layer, all 24 heads. CPS=1 is worse (2.3–2.6
  us/token); CPS=4 is about the same as CPS=2. At this rate the GDP recurrence alone costs
  about 32 x 1.5 ≈ 50 us per prompt token. That is ~50 s for a 1M-token prefill, so long
  prefill needs the chunkwise WY form [DR] (see gaps).
- **Recurrence, decode (T=1).** 19–28 us in this run but 4.2–6.1 us in an earlier
  identical run (same code). At T=1 the time is dominated by GPU clock/launch state, not
  by the 1.5 MB fp32 state round trip, so treat 4–20 us as the range. Across 32 layers
  that's roughly 0.15–0.65 ms/token, before fusing.
- **Conv + SiLU over 16896 channels.** 1.4 us at T=1; 0.27 us/token at T=64 (~550 GB/s).
- **Gates and out gate.** Each is 1.5–4.3 us per dispatch at T=1, and at most 0.07
  us/token at T=64. For decode these are pure launch overhead, which points to the fusion
  item below.

## 6. Gaps and open questions for integration

1. **Verify A2/A4/A8/A9 against the real implementation** (see above). The kernels
   already take parameters for A6, A7, A8 and A9, so changing those needs no rewrite. A2
   is only a reshape, and A4 is a single line in the kernel.
2. **bf16 vs fp32 state.** State is kept in fp32. It costs 786 KB per layer, 25 MB per
   sequence across 32 layers, plus conv state of 3 x 16896 x 4 B = 203 KB per layer
   (6.5 MB). bf16 storage would halve the decode traffic. However, the delta rule
   repeatedly subtracts nearly equal quantities (`v - S^T k`), and with decay near 1 the
   state integrates over very long horizons. I recommend keeping fp32 state. I have not
   measured bf16 state drift; that test needs real activations.
3. **Prefill throughput.** The per-token sequential recurrence is fine for decode and for
   short prompts. A chunkwise-parallel kernel is needed for long prompts: the WY/UT
   representation of the Householder products [DR], applied over the NH-times longer
   interleaved stream as FLA does. Use this naive kernel as its oracle.
4. **Fused decode kernel.** conv → gates → recurrence → out gate takes 4 dispatches per
   layer. Fusing them, with q/k/v consumed straight from the projection output, removes
   about 3 launches x 32 layers per token.
5. **Projections are out of scope.** wq/wk/wv/w_beta/w_decay/wo_gate/wo are ordinary
   BF16 matmuls for the engine's GEMM/GEMV path. `gdp_ref.gdp_layer` defines how they
   connect, and is exercised at d_model=16.
6. **`attention_connection.{reader.read_logit, writer.write_logit,
   writer.discount.retention_logit}` [3].** These exist per layer for both GDP and DSA
   layers, and as `ffn_connection` on FFN layers. They look like multi-stream residual
   (hyper-connection) mixing at layer level, not part of GDP. They are unimplemented and
   belong to the layer-composition workstream. The fact that they are also [3] is
   probably a stream count that coincides with num_householder.
7. **Layer census vs README.** The README table says "40 DSA + 32 GDP". The manifest
   disagrees:
   - Only 44 of the indices 0..71 have any `layers.N.*` tensors. The other 28 (6, 8, 10,
     13, 15, …, 67) have none.
   - Of those 44: 32 are GDP attention layers (0, 2, 4, 7, …, 70), 20 of them with MoE.
     8 are DSA attention layers with MoE. 4 are FFN-only.
   - So there are 40 attention sublayers: 32 GDP + 8 DSA, not 40 DSA.

   Reconcile this before writing the layer scheduler. The 28 missing indices may be
   named differently in the source or skipped by the converter.
8. **Offline `.metallib` path untested** (no Metal Toolchain), as noted at the top.
9. **Citations not re-verified this session** (WebFetch denied); see the note in §2.
