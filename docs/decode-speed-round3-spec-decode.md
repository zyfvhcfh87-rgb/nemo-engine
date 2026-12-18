# Decode speed round 3 — spec-decode merge (2026-12-18)

Merged `spec-decode` (`d9d9615`) on top of dense-int8 (`0a26c24`). Two branches had rewritten the
same files; conflicts resolved: backend_kernels.metal (union: dense i8-tiled + shuffle-wide kernels),
backend_metal.mm kernel list (union), main.cpp (keep dense logits-dump block, take spec resolution).
Merged dispatch: dense-quant's wide i8/fp8 path wins when aligned (int8 always, fp8 W.wide);
shuffle-wide small-n kernels serve the leftover non-wide bf16/fp8; tiled/plain fallback after.

Suites on merged main: metal 17/17 (176 checks) x2, orchestrator 14/14 (224), diag 11/11 (518) + 6/6 (175),
router 25/25 (269), kvsam 19/19 (18622). Greedy chat output byte-identical plain vs --spec mtp vs
--spec lookup (same sha256 hash on merged build).

## Real-weight matrix (locked, merged build; 64 prompt / 64 tokens; box partly busy)

| prompt | plain | spec mtp d1 | lookup d6 |
|---|---|---|---|
| English prose (mtp_prompt_en.txt) | 52.8 tok/s, p50 18.6 ms | 48.9 tok/s (1.47 tok/step, acc 0.465), p50 30.0 ms | – |
| code (spec_prompt_code.txt) | 52.0 tok/s, p50 18.9 ms | **57.1 tok/s (1.10x)**, 1.75 tok/step, acc 0.75 | – |
| repetitive (spec_prompt_repeat.txt) | 56.5 tok/s, p50 17.5 ms | – | **118.9 tok/s (2.1x)**, 6 tok/step, acc 0.83 |

`--sw-dense all` on merged base: neutral (53.0 vs 52.8) because int8 weights take the wide path anyway;
kept default `multi`.

## What this means

- MTP d1's 1.47x headline was measured against the pre-dense base (27.7 tok/s). After dense-int8,
  plain decode is 17-19 ms/step so verify (n=2, extra experts + IO wait + 4.3 ms draft, ~30 ms/step)
  no longer pays on prose; on code it still gives +10%; lookup on repetitive text gives 2.1x.
- Defaults: spec off; --mtp-depth default changed 3 -> 1 (depth 2-3 lose on prose/code everywhere).
  --spec mtp for code-like output, --spec lookup for repetitive text.
- Remaining spec levers: adaptive spec mode (auto lookup -> mtp), combined lookup+MTP draft,
  smaller verify IO (n=2 reads ~3x IO wait of a plain step).

## Child artifacts (spec-decode branch, merged)

Shuffle-wide small-n dense kernels (bitwise dense_matvec), GPU GDP state snapshot copy, prompt-lookup
drafting (--spec off|mtp|lookup, --spec-depth, --lookup-ngram/-min-ngram), shared SpecTarget,
grouped-expert t2/t4 kernels, tools/spec_prompt_{code,repeat}.txt + mix, tools/dense_sw_probe.mm,
tests (orchestrator spec tests, test_metal_equiv), REPORT-spec-decode.md.
