# Decode speed round 7 — prefill MMA, wide-kernel dispatch fusion, host sampler, sampled-chat auto (2026-12-18)

All four levers delegated to Claude Code Opus 5.5 (xhigh) in parallel off b002680. Merged: prefill-mma
(ef0af54, c0f375b, 6fe2928), dense-wide (c4c2c60, 271449e, 01ce458, 2681184; + san fix d136cef),
experts-gap (74aded6), spec-chat (7346d96, 88204cd, 3cdf682, a7b6749). Merges: 801e894, c7888f1,
60441b0, 4f248b4. Suites on merged main: metal 20/20 (219) x2, orchestrator 17/17 (263), diag
12/12 (561) + 7/7 (230), router 29/29 (553), kvsam 19/19 (18628) -> after spec-chat merge
orchestrator 17/17 (269), metal 20/20 (220) x2 (san fix) — all green.

## Merged 1 — prefill on GPU tensor units (prefill-mma)

Int8/fp8 dense projections for n >= 16 run as MPP matmul2d on the GPU tensor units (64-token tiles,
`mma_dense_min = 16`), BF16 routers on tensor units with x as fp16 hi+lo (`--mma-xs`), dense-check
max-|x| per class.

| | before | after |
|---|---|---|
| code-512 prefill | 2268 ms | **1504 ms (-34%)** |
| en prompt-hot prefill | 893 ms | **579 ms (-35%)** |
| dense GPU time in prefill | 1454 ms | **228 ms (-84%)** |
| decode | unchanged | unchanged |

## Merged 2 — dispatch-count collapse (dense-wide)

Premise corrected: the wide kernels are already at the ~590 GB/s load-only ceiling; the cost was
845 serial dispatches/step at 3-5 us each. Changes: grouped wide matmul (GDP x6, DSA wq/wk/wv/iwk/iwp,
MoE router + lookahead routers + latent down; `kGroupMax=8`), fused epilogues (ffn_act into w1,
add(shared) into MoE up, wide_write into GDP wo/DSA wo/dense w2/MoE up), paired `wide_read_norm2`,
`gdp_prep` (conv q/k/v + gates in one dispatch, -96 dispatches). **845 -> 438 dispatches/step.**
i8 wide no lm-head 438->4.335 ms (501 GB/s), fp8 479->2.927 (474 GB/s), bf16 278->0.458,
gdp_mixer 0.577->0.419, wide_read_norm 0.669->0.533. Locked A/B p50 14.811 -> 13.887 (-0.934),
67.5 -> 72.0 tok/s, bitwise logits + identical chats.

San-only bug caught at merge, fixed in d136cef (test harness only): the test's `Pages` helper
munmapped a region still registered with the backends; ASan's large allocator reused that range for
later inputs and `resolve_in` bound them in place to the stale no-copy buffer (`mtu`,
gdp_fused_prep=false, wrong from chunk 0; exactly the oldest conv-history slice of k and v). Fix:
`Pages` keeps the range reserved (mmap PROT_NONE) + msync guard. No src change; fused path was
correct throughout (<= 2.4e-6 vs CPU).

## Merged 3 — host sampler (experts-gap)

Premise wrong: the 0.25 ms experts gap is SLC memory-context cost (same kernel: 74.9-75.8 us in
context vs 67.2-67.5 back-to-back; flat 75.3 us over 1764 cbs/step, p10 74.5 p90 76.3). Real fix was
the host sampler: `Sampler::sample` 354 us at V=262144 -> NEON `argmax_checked` + min_p 16-block
pre-cut (exact cut minus 1e-6 rel + 1e-30 abs, rounded down; 7500/7500 bit-identical) -> 23.4 us.
Locked A/B p50 14.824 -> 14.574 (-0.250), 67.4 -> 68.6 tok/s; inter-step GPU gap 549-572 ->
244-307 us. Added `NEMO_CB_TRACE` + tools/cb_trace.py. No-gos: cb merged (85 -> 57 cbs/step but
14.89 -> 14.92), 4 load-scheduling variants, wait spin, kick cb. Remaining: ~4.8 us/layer
in-context kernel loss (0.13 ms/step), ~150-170 us driver latency.

## Merged 4 — `--spec auto` under sampled chat (spec-chat)

**Finding 0**: bench/chat default to temp 1.0 / top_p 1.0 / min_p 0.005; earlier "greedy" tables
were sampled at temp 1.0. True greedy needs `--temp 0` (q_top = 1, d2 thresholds inert).

b002680 auto lost 1-7% on prose chat under sampling (MTP gate only closed on acc_ema < 0.55 &&
q_ema < 0.42, and the MTP head is confident on prose it predicts poorly). Changes (AutoSession only,
defaults unchanged): cost-normalized MTP gate (EMA of tok/step / step cost 1.58 d1, 2.1 d2; closes
below 0.88), flat-prompt close at 0.97, cooldown halved to 32 steps, d2 also needs d1 acceptance
(`mtp_d2_min_acc` 0.7), `chat --prompt-file`. After (temp 0.7, fresh seeds): prose 67.2 (1.012x),
en 63.6 (0.993x), mixed 57.2 (1.034x), code 68.0 (1.228x), code2 65.3 (1.164x), rep 110.4 (1.811x).
Every final cell >= plain -1%. Greedy identity holds (plain vs auto ids identical on en/code/rep).
Threshold sweep 0.5-0.9: flat; keep 0.6/0.35, min_acc 0.7. `--spec` stays default off.

## Parent verification (quiet box, all children exited, worktree-local snapshot)

Warmed interleaved A/B, main (4f248b4) vs nemo_b0 (b002680), tools/round7_bench.sh:

| | b002680 | round 7 main |
|---|---|---|
| 64/64 decode p50 | 14.33 ms | **13.18 ms (-1.15)** |
| 64/64 decode tok/s | 69.7 | **75.9 (+8.9%)** |
| code-512 prefill | 2555-2960 ms | **1861-1882 ms (-27..-36%)** |

Greedy chat hash 8883d582bf69e34c identical to round 6. Caution: the first bench after idle reads
cold (57 tok/s / 16.6 ms on this box) — always warm first. Combined round-6 -> round-7 gain from
the recorded r6 numbers (14.95 ms p50) is ~1.8 ms/step.

## Not merged / left

config: dense4 int4 (quality), gpu-routing, fp8-lut (round 5-6 no-gos) remain off main. Spec auto
still not a default: beneficial only with structure (code, repeats, quoted context).
