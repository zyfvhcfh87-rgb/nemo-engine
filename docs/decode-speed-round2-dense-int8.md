# Decode speed round 2 — dense int8 (2026-12-18)

Merged `dense-quant` (`0a26c24`, child commit `1e6692f`). Independent re-verify by parent:
suite green on merged main (metal 16/16, orchestrator 13/13, diag 11/11 + 6/6, router 25/25),
locked real-weight bench on branch: decode 55.8 tok/s p50 16.8 ms (hit 96%, evict 0),
512/64 prefill 4.57 s (112 tok/s), decode after prefill 53.4 tok/s, chat coherent.

| | before (9670a48) | after |
|---|---|---|
| decode 64/64 | 27.2-27.9 tok/s, p50 35.4 ms | **56.6-57.0 tok/s, p50 16.4-16.8 ms** (2.07x) |
| prefill 512 tok | 6.69 s | **4.37-4.57 s** (1.5x) |
| matmul time/step | 28.1 ms | 10.2 ms |
| fp8 path (104 calls/step) | 8.64 ms | 3.0 ms (wide fp8 kernels, same numbers) |
| init cost | — | 186 ms (300 BF16 dense tensors -> int8, 4.23 -> 2.18 GB) |

What changed: BF16 dense matmul weights quantized at load to int8 (per-128-col scales, lm-head scheme);
router gates kept BF16 (quantizing them moved sampling TV 1.40e-2 -> 1.72e-2 for ~0.3 ms);
all dense matmuls (int8, fp8, leftover bf16) go through "wide" readout-class kernels (TB=1 decode,
TB=8 n>1, token-tiled bitwise identical); fp8 wide kernels use the same block-32 scale indexing.

Quality: teacher-forced argmax agreement vs old default 124/128 (English) / 251/256 (synthetic);
logits rel-L2 median 1.6e-2; sampling TV mean 1.4e-2. Most drift is kernel summation order, not the
int8 weights (exact weights + new kernels already flip 1/128 and 4/256 near-ties).
`--dense bf16 --dense-wide off` reproduces the old engine byte-identically; `--dense-skip router,idx_k`
keeps gates and indexer key projection exact. Greedy chat reply matches old reply for first 478 chars
(~85 tokens), stays coherent after. MTP depth-1 sanity on the branch: 46.3 tok/s vs 23.1 before.

Gaps: footprint 512-run 29.0 -> 31.2 GB; idx_k quantization only validated <2048 ctx; MTP only sanity.
