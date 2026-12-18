# REPORT-wnorm.md — wide_read_norm one-pass cache + fp-contract scope (2026-12-18)

Branch `wnorm-fusion` on main `ecad0d8`. One file changed: `kernels/backend/glue_kernels.metal`
(+100/−20). No host / backend / model code touched; root Makefile untouched.

## 1. What changed (file:line)

`kernels/backend/glue_kernels.metal`

- **wide_read_norm one-pass cache** (`:154-208`; helpers `WRN_MIX_ONE` `:143-151`).
  Pass 1 mixes the S streams, `bf16_round`s and accumulates `ss` exactly as before, and caches
  the rounded row in **threadgroup memory** `mix[d]` (`:158`; thread `tid` owns `d = tid, tid+nt, …`
  and reads back only its own slots, so no cross-thread barrier is needed). Pass 2 is
  `orow[d] = mix[d] * r * wc[d]` (`:207`) — the second S-stream read and the second mix are gone.
  The norm weight `w` is prefetched into threadgroup memory `wc` (`:159`) during pass 1 (same
  chunk loads), so pass 2's only loads are TMEM. Threadgroup memory: 264 B (`sh`) + 12 KB (`mix`)
  + 12 KB (`wc`) = 24.3 KB, fits the 32 KB limit; only this kernel uses it.
  Fast path (`:180-190`, `p.S == 3 && p.D == nt * 12`: the model's S=3, D=3072, nt=256 → 12
  elements/thread) loads the 12 elements in chunks of 4 (12 stream loads in flight, plus 4 `w`
  loads), then mixes/stores/dd-accumulates them in ascending d order. Per-element arithmetic is
  unchanged (`m = 0; m = m + c0*st0; m = m + c1*st1; m = m + c2*st2; bf16_round`), dd `ss` order is
  unchanged → output is **bitwise identical**. `p.D > 3072` keeps the old two-pass path (`:160-177`);
  other S / D use the generic cached loop (`:191-204`).
- **tg_sum trailing barrier** (`:96-112`, `template <bool kReuse = true>`): `kReuse=false` drops the
  "sh reusable" barrier when a threadgroup calls `tg_sum` once (wide_read_norm `:170/:206`,
  rmsnorm_rows `:236`); `layer_norm_rows` still calls it twice and keeps the barrier (`kReuse=true`).
- **fp contract pragma split** (was one file-wide `off` at old `:32`):
  `off` for the dd helpers (`:56`), then `on` (`:122`); `off` around wide_read_norm
  (`:142` … `:210`); `off` around wide_write (`:216` … `:228`); rmsnorm_rows / layer_norm_rows /
  vec_copy16 / vec_add compile with the default `on` (dd helper bodies keep their parse-time
  `off`, so their arithmetic is unchanged); `off` around moe_combine (`:279`).
  Header exactness comment updated (`:15-29`).

Iterations that were rejected on measurement (kept for the record): a per-thread register array
`float mix[12]` (12 unrolled copies) was **slower** than the two-pass kernel (probe mean 16.7 vs
16.0 us; values live across `threadgroup_barrier` spill); a threadgroup-memory cache with the
original loop gave 14.5 us; the `S==3` chunked prefetch gave 10.2 us in the real bench; the `w`
prefetch gave 6.8 us (final).

## 2. Bitwise checks (unchanged goldens, nothing re-baselined)

`tests/test_metal_equiv` opt and ASan/UBSan:
- `wide_read_norm S3 D64: 0/320 elements differ in bits`; `S3 D3072: 0/15360 differ` (max rel 0).
- lockstep: `wide_read_norm 505 calls, max rel err 0.00e+00, 0/284416 elements differ in bits`.
- `rmsnorm (w / no w) 0+0, layer_norm 0 of 768 differ`; `wide_write: 0 differ`;
  `moe_combine: 0/128 differ`; `add: 0 differ`; lockstep wide_write 0/608256, rmsnorm/layer_norm
  0/61952, add 0/78848, moe_combine 0/39424 (ffn_act pre-existing 1141/3000 bits, outside this file).

## 3. Measurement

Host: M5 Max 64 GB, macOS 27.2.1; shared box (other agents' jobs ran during the A/B), all real
runs via `tools/realrun_lock.sh`. Bench: `--backend metal --prompt-file tools/mtp_prompt_en.txt
--prompt 64 --tokens 64`, warm snapshot, 63 decode steps, 6363 wide_read_norm calls (101/step).
`--log-level debug --kernel-events on` for the per-kernel table (mean of 2 old + 2 new runs,
old = `--kernels-dir` pointing at the ecad0d8 glue kernel, same binary).

### Per-kernel (decode phase, kernel events)

| kernel | calls/step | old us/call | new us/call | old ms/step | new ms/step | delta |
|---|---|---|---|---|---|---|
| **wide_read_norm** | 101 | 16.0 (p50 15) | **6.8 (p50 7)** | **1.62** | **0.69** | **−0.93** |
| wide_write | 72 | 3.2 | 3.2 | 0.230 | 0.229 | 0 |
| rmsnorm | 28 | 5.6 | 5.7 | 0.158 | 0.160 | 0 (noise) |
| moe_combine | 28 | 5.1 | 5.2 | 0.143 | 0.146 | 0 (noise) |
| layer_norm | 8 | 13.9 | 13.2 | 0.111 | 0.106 | 0 (noise) |
| add | 28 | 2.0 | 2.1 | 0.056 | 0.058 | 0 (noise) |
| decode kernel sum (all) | — | — | — | 16.13 / 15.99 | 15.46 / 15.12 | −0.66 / −0.87 |

Only wide_read_norm moved; its drop is 0.93 ms/step of the decode kernel sum. Micro probe
(`build/wnorm/wrn_probe`, per-op timestamp encoders, 1500 calls): old 10.45 us one-encoder /
p50 15 us per-op; S=3 chunked prefetch 5.59; + `w` prefetch 4.64 us (interleaved 6×, stable
when the box is quiet); one-encoder batch 10.45 → 4.2 us.

### Locked A/B, decode step p50 (`--log-level warn --kernel-events off`)

4 interleaved pairs, worktree-local `--arena-warm-file` (all warm_ok=true; the shared
`~/.cache/.../arena-warmstart.bin` was overwritten mid-run by another worktree → two cold
"manifest hash mismatch" runs, discarded, then re-measured isolated):

| pair | old p50 | new p50 | delta | decode tok/s old → new |
|---|---|---|---|---|
| 1 | 15.71 | 14.85 | −0.86 | 63.5 → 67.2 |
| 2 | 15.81 | 14.85 | −0.96 | 63.1 → 67.1 |
| 3 | 15.70 | 14.80 | −0.89 | 63.7 → 67.6 |
| 4 | 15.82 | 14.79 | −1.03 | 63.1 → 67.5 |
| **median** | **15.76** | **14.82** | **−0.925 ms** | **63.3 → 67.4 (+6.4 %)** |

Target ≥ 0.8 ms/step is met (−0.86…−1.03 ms, median −0.925). An intermediate run (S=3
prefetch, before the `w` prefetch) measured 10.2 us/call / 1.04 ms/step and p50 deltas
−0.39…−0.67 ms, showing the last 3.4 us/call came from the `w` prefetch + quieter box.

## 4. Stretch part 2 — fold read+norm into the consuming matmul: DEFERRED

Not implemented; the complexity is not justified at the current numbers (wide_read_norm is now
0.69 ms/step total). Reasons:
- Every consumer is a matvec whose threadgroup covers only 8 weight rows (`dense_matvec_*_wide_t1`
  NSG=8; mxfp4 shared expert NSG=4). A fused kernel would redo the norm (36 KB stream reads +
  12 KB `norm_w` + dd sum + rsqrt) in **every** threadgroup: readout 262144 rows → 32768
  threadgroups → +1.6 GB of extra reads; w1 12288 rows → 1536 TG → +74 MB on top of a 75 MB
  weight read; GDP `w_beta` (72 rows) would pay 48 KB of norm per 9 threadgroups (~9× its
  weights). It only breaks even at ≳128 rows per threadgroup, i.e. a new fewer-threadgroup
  layout per matmul family.
- The normalized row is shared by 4–7 consumers per site (GDP `x_in` → wq/wk/wv/w_beta/w_decay/
  wo_gate; DSA `x_in` → wq/wk/wv/iwk/iwp + indexer layer_norm; FFN `xffn` → w1/w2; readout `hs`
  → output), so folding into one matmul leaves the other consumers needing the wide_read_norm
  output; the launch only disappears if every consumer is folded.
- Families to cover: bf16 wide t1/t8/sw, fp8 wide t1/t8, i8 wide t1/t8, tiled dense, mxfp4
  shared experts, plus a backend op taking (streams, logit, norm_w) and model.cpp call-site
  rewrites. Bitwise is achievable (r/m are identical float values cached in TMEM), but the
  plumbing + 6 new kernel variants is an M/L change for a bound of ~0.3–0.5 ms/step more.

## 5. Micro part 3 — fp-contract split: DONE, but ~0 ms saved (goldens pin 2 kernels)

Empirical check with `contract(on)` for the elementwise kernels and `off` only around the dd
helpers / wide_read_norm:
- **wide_write with FMA: fails the bitwise golden** — test `wide_write: 12815/15360 differ`
  (D=3072), `250 differ` (D=64; `dw == 0` in `test_metal_equiv.cpp:483`), lockstep
  `wide_write 180631/608256 differ`. `st*r + u*w` must round separately like ref::wide_write
  (CPU `-ffp-contract=off`) → **contract(off) kept** (`:216`).
- **moe_combine with FMA: fails the bitwise golden** — test `24/128 differ` (`:529`), lockstep
  `15274/39424 differ`, `elems_diff == 0` at `test_metal_equiv.cpp:1202` → **contract(off) kept**
  (`:279`).
- rmsnorm_rows, layer_norm_rows, vec_add, vec_copy16: 0 bits differ with FMA on; they have no
  contractable mul-add outside the dd helpers (a + only for vec_add; ×r×w products), so timings
  are unchanged (table: rmsnorm 5.6→5.7, layer_norm 13.9→13.2, wide_write 3.2→3.2, moe_combine
  5.1→5.2, add 2.0→2.1 us — all noise). The 0.1–0.2 ms the doc hoped for is not reachable without
  re-baselining the goldens, which we did not do.

## 6. Verification

- `bash tests/run_metal.sh all` — 17/17 (176 checks) ×2 (opt + ASan/UBSan), 0 failed.
- `bash tests/run_orchestrator.sh` — 16/16 (253) ×2, 0 failed.
- `bash tests/run_diag.sh all` — 12/12 (573) + 7/7 (230), 0 failed.
- `make test-router` — 29/29 (553); `make -f tests/kvsam.mk test-kvsam` — 19/19 (18622).
- Real chat (`chat --backend metal --temp 0 --max-tokens 24`, locked): "The capital of France
  is" → `[THINK]I need respond to user "The capital of France is". Should complete Paris…` coherent.

Leftovers: `build/wnorm/` holds the probe, variant dirs, logs and A/B JSON (git-ignored); commit
on `wnorm-fusion` is the kernel file + this report only.
