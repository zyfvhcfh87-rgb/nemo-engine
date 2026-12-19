# REPORT-densewide — dense int8 / fp8 wide-kernel decode bandwidth

Branch `dense-wide` (base `b002680`), M5 Max 64 GB, NemoChonk-Nano real weights. Every real run went
through `tools/realrun_lock.sh` with the worktree-local `--arena-warm-file build/ab_snap.bin`.

## TL;DR — the premise is wrong; fixing the real cost (per dispatch) gives −0.93 ms/step

* **The wide kernels are not at 75 % of bandwidth.** Their *marginal* rate (kev time vs bytes) is
  ~590 GB/s, and they match or beat a load-only kernel on the same grid (probe, §2). The low
  "effective" GB/s is a **fixed cost per dispatch**: ~3–5 µs ramp/drain/launch on the serial encoder,
  plus ~5 µs per op in kev mode (one encoder per op). Base decode ran **845 serial ops/step**, many
  tiny (`w_beta` 72 rows: 43 GB/s, `w_decay` 24: 15 GB/s, `iwp` 4: 3 GB/s, BF16 routers: 278 GB/s).
* Faster per-row code doesn't help. 2 or 4 rows per simdgroup is bitwise but no faster (+0.4 % at best,
  down to −10 %), persistent grids are 4–13 % slower, and fp8 already runs at 93–98 % of load-only.
* **What I did instead:** fewer dispatches, each one bitwise with the code it replaces:
  1. **grouped wide matmul**: projections sharing an input run as one dispatch (GDP ×6; DSA
     wq/wk/wv/iwk/iwp; MoE router + lookahead routers + latent down);
  2. **fused matmul epilogues**: `ffn_act` into w1, `add(shared)` into MoE up, and the block's
     `wide_write` into GDP wo / DSA wo / dense w2 / MoE up;
  3. **paired `wide_read_norm`** (MoE shortcut read + attention read: same pre-mixer streams);
  4. **`gdp_prep`**: GDP conv q/k/v + gates as one dispatch instead of four (−96 dispatches/step).
* **Result:** locked A/B p50 **14.811 → 13.887 ms/step (−0.934, median of 3 pairs; 67.5 → 72.0 tok/s)**.
  Real-weight greedy logits are **byte-identical** to base, greedy chat replies are identical, and
  all suites are green.

## 1. Per shape, before → after (kev, `tools/densewide_kev.py`, decode n=1, 62 forwards after the cold one)

| shape (rows×cols, dtype) | calls/step | base µs | base GB/s | base ms/step | after ms/step (`01ce458`) |
|---|---|---|---|---|---|
| GDP wk 9216×3072 i8 | 32 | 54 | 540 | 1.730 | ⎫ one `matmul_group`, |
| GDP wv 4608 / wq 3072 / z 1536 i8 | 3×32 | 29/21/12 | 495/459/408 | 2.003 | ⎬ 18528 rows, 107 µs, |
| GDP beta 72 / decay 24 i8 | 2×32 | 5 / 5 | 43 / 15 | 0.328 | ⎭ 550 GB/s: **3.417** (was 4.061) |
| GDP wo 3072×1536 i8 + wide_write | 32 | 12 + 3.1 | 416 | 0.374 + 0.101 | 0.449 (fused) |
| MoE up 3072×768 i8 + add + wide_write | 28 | 8 + 2.0 + 3.1 | 304 | 0.224 + 0.144 | 0.281 (fused) |
| MoE down 768 i8 + routers 512 bf16 | 28 + 55 | 8 / 11 | 308 / 278 | 0.221 + 0.622 | 0.639 (group k3/k2) |
| DSA wq 4096 + wk/wv 256 fp8, iwk 128 / iwp 4 i8 | 8+16+16 | 29/6/5 | 483/146/80 | ~0.41 | 0.284 (group k5) |
| shared w1 4096×3072 fp8 + ffn_act | 28 | 29 + 2.1 | 483 | 0.82 + 0.06 | 0.842 (fused) |
| shared w2 + DSA wo 3072×4096 fp8 (+ww) | 36 | 29 | 484 | 1.053 + 0.025 | 1.089 (DSA wo fused) |
| dense FFN w1 / w2 fp8 (4 layers) | 4 + 4 | 77 / 83 | 548 / 512 | 0.642 (+ww 0.013) | 0.656 (w2 fused) |
| lm head 262144×3072 i8 | 1 | 1379 | 601 | 1.381 | 1.392 |
| **i8, no lm head (by dtype)** | | | **438** | **4.960** | **4.335 (501 GB/s)** |
| **fp8 (by dtype)** | | | **479** | **2.895** | **2.927 (474 GB/s)** |
| bf16 (by dtype) | | | 278 | 0.622 | 0.458 |
| gdp_mixer / wide_read_norm | 32 / 101 | | | 0.577 / 0.669 | 0.419 / 0.533 (73 ops) |
| **kev GPU sum / ops per step** | | | | **15.02 ms / 845** | **13.68 ms / 438** |

"By dtype" splits each mixed group's time by its weight-byte share. Fused rows carry the epilogue's
work inside the matmul event. kev charges every op ~5 µs extra, so it understates what grouping buys
in the real single-encoder run.

## 2. Probe (standalone, serial encoder, pools ≫ SLC) — `tools/densewide_probe.mm`

| measurement | result |
|---|---|
| empty kernel / tiny 4×3072 i8 matvec | 0.76 / 2.79 µs per dispatch |
| GDP wk 9216: current / r2 nsg8 / r4 nsg4 / load-only | 539 / 518 / 483 / 484 GB/s (r2, r4 BITWISE) |
| GDP step (32 × 7 mats): current, 224 disp → grouped + wo, 64 disp | 4.192 → **3.666 ms** (485 → 555 GB/s, BITWISE) |
| … grouped with r2 rows / persistent grids 80–640 TGs | 3.887 / 3.786–4.121 ms (all worse) |
| wo + wide_write ×32; shared w1 + ffn_act + w2 ×28 | 0.401 → 0.360; 1.565 → 1.536 ms |
| wide_read_norm pairs ×28: 2 disp → 1 (2 TGs) | 0.196 → 0.098 ms |

## 3. Changes (file:line)

* `kernels/backend/backend_kernels.metal:119,150,199`: `{bf16,i8,fp8}_wide_dot` + `wide_store`
  split out of `*_wide_row` (same arithmetic). `:264-306` `dense_group_wide_t{1,8}`: ≤ 8 weights
  (mixed i8/fp8/bf16), 6 buffer slots, one grid; each threadgroup runs its weight's `*_wide_row`.
  `:310,520-583` `ffn_act_f` (shared with `ffn_act`), `EpParams`, `ep_wide_write` (under
  `fp contract(off)`, like `wide_write`), `dense_matvec_{i8,fp8,bf16}_wide_ep_t{1,8}`.
* `kernels/backend/glue_kernels.metal:159,225`: `wrn_body` + `wide_read_norm2` (grid (N, 2)).
* `kernels/gdp/gdp_kernels.metal:137,168,206`: `conv_silu_ch` / `gates_el` bodies + `gdp_prep`.
* `src/core/backend.hpp:187,192,224`: `matmul_group`, `matmul_ep` (`MatmulEpilogue` `:118`), and
  `wide_read_norm2`. The CPU/default versions run the separate ops. `BackendOptions::gdp_fused_prep` `:92`.
* `src/core/backend_metal.mm:351` `wide_kind`: one predicate shared with `matmul()`, so a group only
  replaces dispatches that would have used the same wide kernels (n > 1 / prefill too).
  `:372` `matmul_group` (anything off the wide route falls back to per-weight `matmul()`),
  `:447` `matmul_ep`, `:517` `gdp_prep` dispatch, `:724` `wide_read_norm2`.
* `src/core/model.cpp:1259,1268` `mm_ep` / `mm_group`. Call sites: `:1372` DSA group, `:1391` DSA wo,
  `:1429` dense w1/w2, `:1451` MoE group, `:1671` MoE up, `:1766` paired read, `:1784` GDP group,
  `:1792` GDP wo.
* `src/diag/tracer.*`: `matmul_group` events carry `k`, `r0`, `wb`. `tests/test_diag.py` accepts them
  and no longer requires a separate `wide_write` event on Metal.
* `tests/test_metal_equiv.cpp`: `dense group` test (21 group cases + 48 epilogue cases, BITWISE, plus
  fallbacks), `wide_read_norm2` vs 2× `wide_read_norm` BITWISE, `gdp_mixer` fused vs 4 dispatches
  BITWISE (y + state, small and real dims, ± decay lower bound). Tools: `tools/densewide_probe.mm`
  (+ `_kernels.metal`), `tools/densewide_kev.py`, `tools/densewide_ab.sh`.

## 4. Locked A/B (`tools/densewide_ab.sh ab 3`: bench prompt 512, tokens 64, p50 ms/step, base/new interleaved)

| build | pair 1 base → new | pair 2 | pair 3 | median Δ | tok/s (median) |
|---|---|---|---|---|---|
| `c4c2c60` grouping | 14.989 → 14.289 | 14.862 → 14.179 | 14.785 → 14.197 | −0.683 | 67.2 → 70.4 |
| `271449e` + epilogues + paired read | 14.937 → 14.137 | 14.873 → 14.066 | 14.963 → 14.316 | −0.800 | 67.0 → 70.7 |
| **`01ce458` + gdp_prep (final)** | **14.811 → 13.872** | **14.806 → 13.887** | **14.826 → 13.892** | **−0.934** | **67.5 → 72.0** |

## 5. Bitwise / correctness

* Real-weight greedy logits dump (`--prompt 512 --tokens 32 --temp 0 --mtp off`, 32 readouts,
  33.5 MB): **byte-identical** to base for `c4c2c60`, `271449e` and `01ce458`.
* Real greedy chat ("In two sentences, why is the sky blue?", 96 tokens) on `01ce458`: reply text
  identical to base, plain and `--spec auto` (same MTP drafts/accepts: 8/3).
* Suites on `01ce458`: `run_metal.sh all` 19/19 ×2 (214 checks), `run_diag.sh all` 12/12 + 7/7,
  `run_orchestrator.sh` 17/17 ×2, `make test-router` 29/29, `test-kvsam` 19/19. All 0 failed.

## 6. Acceptance status and gaps

* **A/B ≥ 0.8 ms/step: met.** −0.934 ms (median of 3 interleaved pairs, spread 0.919–0.939).
* **i8 ≥ 550 GB/s, ≤ 4.0 ms/step (kev): not met.** 4.960 → **4.335 ms** (438 → 501 GB/s). The GDP
  group itself reaches 550 GB/s. The rest is 2–5 MB matrices (wo, up, down) where kev's ~5 µs per-op
  charge is 30–50 % of the call; the real run pays less (see A/B).
* **fp8 ≥ 540 GB/s, ≤ 2.6 ms/step (kev): not met** (2.895 → 2.927; the fused act/wide_write work now
  counts inside fp8 events). The fp8 matvecs are 14–42 MB single dispatches already at 93–98 % of
  load-only, and none can share an input (shared w1 reads `xffn` alone). Closing this needs fewer
  fp8 bytes, not a faster kernel.
* **Rejected (measured):** 2/4 rows per simdgroup, persistent grids, grouping with r2 rows. The fp8
  LUT was not retried (rejected last round).
* **Next levers:** `moe_combine` + latent `rmsnorm` (2×28 dispatches; left alone because the experts
  round works there), DSA internals (8 layers), and a concurrent encoder with explicit barriers
  (e.g. MoE router group ∥ GDP group).
* **Notes:** on a fallback path (> 6 buffers, unaligned X), `TimedBackend` times only the last inner
  op (profiling only). Merge: `matmul()` now uses `wide_kind()`; the prefill-MMA round edits it too.

## Addendum (fix after merge): test `Pages` freed registered regions; a stale no-copy buffer aliased later inputs

**Symptom.** `run_metal.sh san`: `CHECK(ybits && sbits)` failed in the last `gdp_mixer` case (H24/DV64,
lb −0.15). `mtu` (`gdp_fused_prep=false`) was wrong; `mtl` (fused) matched CPU. Only the oldest
conv-history slice of `conv_k` / `conv_v` differed, and that slice holds chunk 0's last k / v token.

**Root cause: a test-harness use-after-free of a registered region, not the GDP kernels.**
`Backend::register_region` regions must stay valid for the backend's lifetime (`backend.hpp:136`;
`PageArena` never unmaps a chunk for this reason). The test's `Pages` helper munmapped on scope exit,
but each `gdp_mixer` case registers its state `Pages` with `mtl` / `mtu`, and both backends live on.
Metal keeps the region's no-copy `MTLBuffer` in `regions_`, and `resolve_in` binds any pointer inside a
registered range in place. Under ASan, the 332 KB `k` and 166 KB `v` inputs of case 3, chunk 0 go to
ASan's mmap-backed large allocator, which reused case 2's freed `ru` range. So `mtu` bound them to the
stale buffer, and the GPU read the old state pages (small values) instead of staging the inputs. `q`
(110 KB, small-size allocator) and the 1-token chunks stayed correct. Temporary instrumentation (now
removed) showed it directly: `case 3 chunk 0: k [11295c800,+331776) inside FREED mtu region
[11292c000,+999424)`, the same for `v`, and nothing for `q`. `mtl`'s stale ranges didn't overlap, so
the fused side passed. The opt build and the other sanitizer mixes use different allocators, so no
overlap occurred there. My round's own `run_metal.sh all` passed san by layout luck (log: 19/19 in both
builds). Production code doesn't do this: no registered region is freed while the backend lives.

**Fix (`tests/test_metal_equiv.cpp` only; no shared src touched).** `:132-151` `~Pages()` frees the
memory but keeps the address range reserved (`mmap(PROT_NONE, MAP_FIXED)` over it, falling back to
munmap), so no later allocation can land in a range a backend still has registered. This also
covers the ~10 other scoped `Pages` registrations in the file, which had the same latent hazard.
`:392-404` adds a deterministic guard: a destroyed `Pages` range must still be mapped
(`msync == 0`; an munmapped one gives `ENOMEM`, which also shows the old helper would fail). The
bitwise `CHECK(ybits && sbits)` (`:451`) and the unfused path are unchanged.

**Evidence.** Before: san 18/19 (1 failed, overlap printed). After: san 2/2 runs plus
`run_metal.sh all` all pass (opt 19/19, san 19/19, 215 checks each, 0 failed), and every
`gdp_mixer` case, H24 lb −0.15 included, reports `fused gdp_prep vs 4 dispatches: y BITWISE, state
BITWISE`. The other suites weren't rerun because only the test file changed.
