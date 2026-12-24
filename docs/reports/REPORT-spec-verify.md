# Speculative verification on NemoChonk Nano

Speculation stays **off**. The regular dense and expert Metal thresholds both stay at 16 tokens,
small-batch dense MMA stays off, and a warm load still restores 50% of the saved expert order.

For repetitive workloads, the measured opt-in settings are
`--spec auto --mma-experts 5 --mma-dense-small 6`. In the server config these correspond to
`model.spec`, `model.advanced.mma_experts` and `model.advanced.mma_dense_small`. The same controls
are in the Model and Advanced views. A change takes effect on model reload.

**Both lower thresholds can change logits and sampled output.** They affect eligible short prompt
tails as well as draft verification. Changing the thresholds does not enable speculation by itself.
Auto retains live prefix reuse and checkpoints but disables disk prefix persistence and spill.

## Decode speed

Committed decode tokens/s on the M5 Max. Each cell gives **sampled / greedy**. The two references
use main at `7e2f6df`. The next three columns use auto with candidate IDs. Expert 5 lowers only
the existing expert threshold. The last column also enables the new dense threshold at 6.

| Prompt | Plain | Main auto | IDs only | Expert 5 | Expert 5 + dense 6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Repeated text | 60.17 / 58.30 | 93.14 / 104.10 | 94.12 / 103.76 | 103.94 / 122.94 | 111.36 / 127.06 |
| Code | 57.31 / 57.78 | 64.87 / 92.56 | 65.36 / 91.66 | 64.25 / 101.58 | 66.13 / 102.53 |
| Mixed chat | 57.06 / 42.42 | 63.61 / 55.29 | 61.75 / 56.20 | 64.07 / 56.82 | 64.10 / 55.99 |
| Prose | 63.24 / 59.33 | 62.58 / 59.91 | 62.32 / 57.25 | 62.36 / 59.18 | 62.06 / 60.61 |

- The pair passed the sampled speed gates against main auto. Repetition reached 1.196× (goal 1.10×),
  the four-class geometric mean reached 1.051× (goal 1.03×), and the slowest class was 0.992× (floor
  0.98×). The geometric mean including process startup and teardown was 1.017×. Expert 5 alone
  reached 1.026× on decode. Plain decoding remained fastest on sampled prose.
- IDs alone reached 0.996×. The mixed-chat seed 4 slowdown (57.84 vs 65.03 tokens/s) did not repeat
  in two extra pairs in opposite orders (66.55 vs 55.44 and 66.10 vs 64.94, excluded from the table).
  The CPU work shrank, with no established end-to-end speedup.
- Main auto proposed 2,342 drafts and accepted 1,644. The pair accepted 1,649 of 2,352. Both yielded
  1.67 committed tokens per step. Main auto reached six or more verification rows 138 times on
  repetition, five on code and zero on mixed chat or prose. In separate greedy repeat profiles,
  median GPU time over 16 seven-row steps fell from 43.82 ms with IDs to 34.28 ms with expert 5 and
  32.38 ms with both. Expert wave I/O waits averaged 1.74, 1.90 and 2.00 ms per decode token.
  These waits can overlap GPU execution. No physical SSD measurement was made.

## Exact verification and numerical changes

The target sampler already visits candidate IDs in ascending order. A discarded ID has zero
target probability and zero positive rejection residual. Reusing those lists for residuals and
draws preserves the order of additions and random draws. Rows without a list use the dense path.
A decision-only CPU test with 64 active IDs out of 262,144 reduced a bonus draw from 368 to
0.09 µs and a rejection from 494 to 0.12 µs (median of nine rounds of 128 calls after warmup).
These timings exclude candidate construction and model evaluation.

All 4,480 ID-only output tokens matched main auto, including the first token and all logged draft
decisions. Synthetic checks also compare RNG state, sparse and dense rows, stale scratch space and
rollback after rejection. On repeated text all 95 matched greedy verification rows were bitwise
identical to sequential decoding with IDs and default math.

The small dense route compiles 16 × 128 tiles for eligible batches up to 16 tokens. Regular dense
MMA takes precedence when active. At the measured settings the small route covers 6–15 tokens.
Both optional thresholds preserved every requested greedy token here, but changed sampled text
on all four repetition seeds. On the first seed the combined settings diverged at token 83 even
with the same argmax. At that decision, total variation after min-p was 0.00912. Over 95 identical
greedy histories per prompt, maximum relative logit L2 error against IDs was 0.1324 on repetition
and 0.2140 on code. This includes accumulated state differences. These checks do not establish
quality equivalence.

## Prefix reuse and measurement conditions

A separate loopback test of the packaged helper returned identical 32-token greedy responses in
off and auto modes. Both reused 608 of 648 tokens on a follow-up and 576 of 608 at a sibling
checkpoint. After reload, off restored 608 of 608 tokens (1.32 ms to first token). Auto reused
zero (1,818 ms). Those timings exclude the reload itself. The expert snapshot was the same.

These measurements come from the pre-integration experiment on Apple M5 Max, 64 GiB, macOS
27.2.1, with `NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL`, Metal int8 dense and head, context 16,384,
chunk 64, prefill block 1,024, four I/O threads, prefetch width 0 and auto lookup depth 6.
Each class used its own frozen seed-0 warm-up snapshot. Every measured process restored
3,855 of 7,710 slots in a 24 GiB arena with writeback disabled. Runs were serial and interleaved
with no KV reuse. OS caches were warm and uncontrolled.

Raw bench prompts were `tools/spec_prompt_repeat.txt` and `tools/spec_prompt_code.txt` (512-token
limit, 290 and 512 actual). Chat used `tools/chat_prompt_mixed.txt` and `tools/chat_prompt_prose.txt`
(304 and 53 tokens after templating). Sampled runs used temperature 1, seeds 1–4 and 256 output
tokens. Greedy checks used temperature 0, seed 1 and 96 tokens. Top-p was 1 and min-p 0.005.
The rate divides total requested output tokens after the first by total decode time, charging the
full final step even when it exceeded the cap. One prompt per class and a single greedy run per
configuration limit generalization.
