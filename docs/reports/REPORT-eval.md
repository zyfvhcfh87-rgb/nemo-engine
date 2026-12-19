# Quality evaluation harness: `nemo eval` (GitHub issue #1)

Branch `eval` (base `d7028a0`), worktree `~/nemo-engine-eval`. SYNTHETIC models only in this
round: nothing opened `weights/**`, the real `tekken.json` / `params.json` / `manifest.json`, or
`~/Downloads/**`. Real-weight numbers are the parent's run (command block at the end).

## Result

- **`nemo eval`** is a new CLI command with two deterministic, teacher-forced modes:
  - **Perplexity** over a text corpus (`--corpus`). Reports perplexity, mean NLL, bits-per-byte,
    top-1, per-window perplexity min / median / max, tok/s and peak memory.
  - **Multiple-choice scoring** (`--mcq FILE.jsonl`). Reports accuracy, length-normalized
    accuracy, ties, confusion matrix, NLL of the correct answer and the correct-vs-best-wrong
    margin.
- The quantization and kernel flags are common flags, so they pass through: `--dense`,
  `--dense-skip`, `--lm-head`, `--mma-dense`, `--dense-wide`, ... . The summary echoes them under
  `config`, so two runs can be compared as a regression gate.
- **`tools/eval_quality.sh`** wraps the real-weight runs:
  - It runs `corpus_en.txt` (ctx-len 2048, Metal) and optionally the MCQ smoke set.
  - Each run goes through `tools/realrun_lock.sh` with a worktree-local arena snapshot.
  - `--compare` adds `--dense bf16` runs and a delta table. `--variant NAME="FLAGS"` adds other
    variants.
  - `--baseline FILE --gate REL` is the regression gate (exit 3 on failure).
  - `--dry-run` only prints the commands. The script refuses to run if the weights are missing.
- **Validation on the synthetic model:**
  - Perplexity agrees with an independent oracle, the decode-step path driven through
    `bench --logits-ref/--logits-dump`, to |Δ nll_sum| ≤ 3.6e-12 over 404 tokens, in 1 window,
    7 windows and 16 sliding windows.
  - CPU vs Metal mean NLL differs by 4.0e-7 relative with the exact configuration and 5.9e-6 with
    the defaults.
  - Results are bitwise deterministic run to run on both backends, and on CPU also across
    `--chunk`.
- **Tests:**
  - `tests/run_eval.sh all`: unit 10/10 (2076 checks) and integration 13/13 (363 checks) at -O2;
    unit 10/10 and integration 10/10 (322 checks) under ASan + UBSan.
  - Every existing suite is green, including the default-behaviour tests: chat, bench, greedy and
    serve are unchanged.

## 1. What was built

| file | what |
|---|---|
| `src/app/eval.hpp` | The protocol, documented at the top, plus the pure helpers: `plan_windows`, `token_nll`, `score_rows`, `median`, `parse_mcq_jsonl`, `render_mcq`, `pick_choice`. |
| `src/app/eval.cpp` | The helpers and the command. `run_eval` does a preflight (input, tokenizer, `max_seq_len`, `--ctx` sizing) before `load(E)`, then the perplexity or MCQ loop. |
| `src/main.cpp` | Adds the `eval` command, its flags (recorded in `Opts::eval_flags`), usage text and dispatch. |
| `src/app/engine_host.{hpp,cpp}` | Eval fields in `Opts`, `Opts::ctx_set`, eval validation, `Engine::eval_out`, and the `cmd == "eval"` summary branch. |
| `src/diag/log.hpp` | `Json::merge`, plus the `eval` / `eval_window` / `eval_item` events in the schema table. |
| `tests/test_eval_unit.cpp`, `tests/eval.mk` | Pure-helper unit tests, built opt and ASan/UBSan. |
| `tests/test_eval.py`, `tests/run_eval.sh` | CLI integration tests (opt, and san `--quick`). |
| `tools/eval_quality.sh` | The real-weight wrapper. |
| `tools/eval_data/{corpus_en.txt, mcq_sample.jsonl, README.md}` | Shipped data, its attribution and the file formats. |
| `tests/diag.mk` | Adds `src/app/eval.cpp` to `DIAG_CORE`, a one-line change. |

**Behaviour of the other commands is unchanged.** `bench` / `chat` / `serve` never reach the eval
code. Changes visible to them:
- Eval-only flags such as `--corpus` were already a usage error for them ("unknown option"). They
  still are, now with the message "… is an eval option".
- The old usage message "--out / --json are vision options" is split into "--out is a vision
  option" and "--json is a vision / eval option".
- `--ctx` now also sets `Opts::ctx_set`. Only eval reads it.

## 2. CLI

```
nemo eval --weights-dir W --corpus FILE [--ctx-len N (2048)] [--stride N] [--max-windows N] [--json] [common flags]
nemo eval --weights-dir W --mcq FILE.jsonl [--n-shot K] [--max-items N] [--mcq-format cloze|letters]
          [--mcq-reuse on|off] [--json] [common flags]
```

**Common flags** pass through: `--backend cpu|metal`, `--dense int8|bf16`, `--dense-skip`,
`--lm-head`, `--mma-dense`, `--dense-wide`, `--chunk`, `--arena-*`, `--log-*`, `--tekken`.
`--log-level warn` keeps both the log and stderr quiet (tested).

**Deterministic.** There is no sampling. Sampling flags (`--temp`, `--seed`, …) have no effect; a
test asserts the NLL is bitwise identical with `--temp 0.3 --seed 99`.

**Guardrails**

Usage errors (exit 2), all caught before anything loads:
- `--corpus` together with `--mcq`, or neither.
- `--ctx-len < 2`.
- `--stride` outside `1..--ctx-len`.
- Negative `--max-windows`, `--max-items` or `--n-shot`.
- A bad `--mcq-format` or `--mcq-reuse` value.
- Perplexity flags with `--mcq`, or MCQ flags with `--corpus`.
- An explicit `--ctx` smaller than `--ctx-len`.
- `--image`, `--out`, `--spec`, or `--mtp` other than off.
- Eval flags on other commands.

Runtime errors (exit 1), also before the weights load:
- A missing or unreadable file, an empty corpus, or an MCQ file with no items.
- A malformed MCQ line. The error names `file:line`.
- `--n-shot` that leaves no items to score.
- A missing tokenizer.
- Positions beyond `params.json` `max_seq_len`. This is checked before any KV reservation: an
  absurd `--ctx-len` used to reach `bad_alloc`.
- An MCQ item longer than an explicit `--ctx`.

During the run:
- Non-finite logits are an error that names the window and position.
- SIGINT stops at the next chunk boundary with `status: interrupted`, exit 130. The partial result
  is reported and covers complete windows / items only.

**`--ctx` sizing.** If `--ctx` is not given, eval sets the KV capacity to what the run forwards:
`min(--ctx-len, corpus tokens)` for perplexity, and the longest item's forwarded positions for
MCQ. KV capacity does not change any logit.

**Output**
- Without `--json`: a header line, one `[ppl] window i/n: …` or `[mcq] item i/n (line L): …`
  line per unit, a final `eval: ppl …` or `eval: accuracy …` line, then the summary JSON as the
  last line.
- With `--json`: the summary is the only stdout line.
- The summary also goes to `--summary-file` and closes the log, as for every command.

Perplexity summary keys:
- `mode:"ppl"`, `corpus`, `corpus_bytes`, `corpus_tokens`, `token_bytes`, `bos_id`.
- `ctx_len`, `stride`, `max_windows`, `windows_planned`, `windows`.
- `tokens_scored`, `bytes_scored`, `forwarded_tokens`.
- `nll_sum`, `mean_nll`, `ppl`, `bpb`, `top1`, `top1_acc`, `window_ppl{min,median,max}`.
- `eval_ms`, `tok_s` (forwarded tokens), `scored_tok_s`.

MCQ summary keys:
- `mode:"mcq"`, `mcq`, `format`, `n_shot`, `reuse`, `max_items`, `items_total`, `items_planned`,
  `items`.
- `correct`, `accuracy`, `correct_norm`, `accuracy_norm`, `ties`.
- `mean_nll_correct`, `mean_nll_correct_tok`, `mean_margin`.
- `pred_hist[]`, `answer_hist[]`, `confusion[answer][pred]`.
- `forwarded_tokens`, `eval_ms`, `tok_s`.

Both modes then add:
- `status`, `cmd:"eval"`, `exit_code`, `[error]`, `backend`, `weights_dir`, `tekken`,
  `log_file`.
- `config{dense, dense_skip, lm_head, mma_dense, mma_xs, dense_wide, sw_dense, tiled_dense, chunk, ctx}`.
- `dense_quant{int8_tensors, bf16_bytes, int8_bytes, wide_tensors, quant_ms}`, `lm_head_dtype`.
- `load_ms`, `arena{…}`, `peak{rss, footprint}`, `warnings`, `errors`, `wall_ms`.

Metric values are printed with `%.17g`, so runs compare exactly.

Log events (`--log-file`, info level):
- `eval`: the run plan.
- `eval_window`: begin, end, score_from, input, scored, nll_sum, ppl, top1, ms, tok_s.
- `eval_item`: line, answer, pred, pred_norm, correct, tie, per-choice `nll[]`, continuation
  `tokens[]`, ctx_tokens, forwarded, ms.

Example: synthetic model, shipped corpus, `--max-windows 2`. The numbers are from random weights
and mean nothing.
```
eval: corpus tools/eval_data/corpus_en.txt | 13592 bytes -> 9080 tokens (+ BOS per window) | ctx-len 2048, stride 2048 -> 2 window(s), 4096 tokens forwarded, 4096 scored
[ppl] window 1/2: tokens 0..2048 (input 2048, scored 2048) | mean nll 9.40244 | ppl 12117.9328 | top1 0.0000 | 3.60 s, 568.2 tok/s
[ppl] window 2/2: tokens 2048..4096 (input 2048, scored 2048) | mean nll 9.46366 | ppl 12882.9164 | top1 0.0005 | 3.42 s, 599.1 tok/s
eval: ppl 12494.5714 | mean nll 9.433050 nats/token | bpb 9.0919 | top1 0.0002 | 4096 tokens / 6131 bytes scored in 2 window(s) (ctx-len 2048, stride 2048) | 7.02 s, 583.3 tok/s
{"status":"ok","cmd":"eval","exit_code":0,"mode":"ppl","corpus":"tools/eval_data/corpus_en.txt","corpus_bytes":13592,"corpus_tokens":9080,...,"ppl":12494.571392607306,...}
```
The synthetic tokenizer is mostly byte-level, which is why it gives 9,080 tokens here. The real
Tekken tokenizer gives about 3K (estimated).

## 3. Protocol (exact; also at the top of `src/app/eval.hpp`)

**Tokenization**
- The corpus file's raw bytes are tokenized once.
- There is no normalization of newlines, CRLF or Unicode.
- Tokenizer: `NemoTokenizer::encode(text, add_special = false)`, the same tokenizer path as
  `bench` / `chat` (`--tekken`, default `<weights-dir>/tekken.json`). `bench --prompt-file` uses
  the same call and prepends BOS.
- Special-token strings in the text are plain text (mistral-common semantics).
- No EOS is added. No chat template is used.

**Windows**
- Call the corpus tokens `T[0, N)`.
- Window `w` covers the targets `T[begin, end)`, with `begin = w·stride` and
  `end = min(begin + ctx_len, N)`.
- It forwards `[BOS] + T[begin, end−1)` into a freshly reset slot, so `end − begin ≤ ctx_len`
  positions.
- Input position `p` predicts `T[begin+p]`. The first target of every window is predicted from
  BOS alone.
- Each token is scored exactly once. A window scores `T[score_from, end)`, where `score_from` is
  the previous window's end.
  - With `--stride` < `--ctx-len`, the overlap is context only (the Hugging Face sliding-window
    protocol).
  - With the default stride = ctx-len, windows are disjoint and everything is scored.
- Chunks made entirely of context positions skip the all-rows readout.
- Windows continue until `T` is covered, or until `--max-windows`.

**Scoring**
- Each chunk is a `NemoModel::forward(…, logits_all, …)` over `--chunk` tokens (default 64): the
  same chunks and kernels as prefill, including the `--mma-dense` path for ≥ 16 tokens.
- `nll = logsumexp(x) − x[target]`, where `logsumexp = max + log Σ exp(x − max)` is computed from
  the f32 logits and accumulated in f64.
- top-1: the argmax (first maximal index) equals the target.
- Rows are scored on up to 8 CPU threads for a real vocabulary. Rows are independent, so the
  result does not depend on the thread count (unit-tested bitwise).
- `ppl = exp(Σnll / scored)`.
- `bpb = Σnll / ln2 / bytes`, where bytes are the UTF-8 byte lengths of the scored tokens. Over a
  full run they sum exactly to the file size; this is tested, and holds for the shipped corpus.

**MCQ**
- One object per line: `{"question": s, "choices": [2..26 strings], "answer": index | "A".."Z"}`.
- Rendering:
  - cloze (default): context `"Question: " + q + "\nAnswer:"`, continuation `" " + choice`.
  - letters: the context lists the choices as `"\nA. " + c0 …` lines before `"\nAnswer:"`, and the
    continuations are `" A"`, `" B"`, ….
- `--n-shot K` prefixes each prompt with the first K items, each followed by its correct
  continuation and `"\n\n"`. Those items are not scored.
- Context and continuation are tokenized **separately** (the lm-evaluation-harness convention):
  `[BOS] + enc(context)` and `enc(cont_i)`.
- Score: the sum of the continuation tokens' NLL. Prediction: argmin.
- Exact ties go to the lowest index and are counted in `ties`. Identical choices produce bitwise
  equal scores (tested).
- `accuracy_norm` takes the argmin of score / UTF-8 bytes of the continuation.
- `mean_margin` = best wrong score − correct score, averaged; > 0 means the correct answer is
  preferred.
- `--mcq-reuse on` (default): the context is forwarded once and snapshotted (KV `truncate` + GDP
  `snapshot_gdp` / `restore_gdp`, the same primitives as serve's path B). Each choice is then
  scored from that state.
- `off`: each choice re-forwards context + continuation from a reset slot. The per-choice NLL is
  the same, |d| ≤ 1e-9 on CPU (tested).

## 4. Validation (synthetic models; numbers prove the plumbing, not model quality)

| check | result |
|---|---|
| Perplexity vs the `bench --logits-ref/--logits-dump` decode-step oracle (n = 1 forwards, NLL recomputed in Python f64), 404-token corpus | 1 window: \|Δ nll_sum\| 3.6e-12. 7 windows (ctx-len 64): 0. 16 sliding windows (64 / stride 24): 0. top-1 equal. |
| Token counts vs `build/tok_cli` (NemoTokenizer driven directly); bytes vs synthetic `tekken.json` | corpus_tokens == tok_cli; bytes_scored == file bytes == Σ token bytes; partial `--max-windows` byte counts exact |
| Window math: 7 plans incl. sliding, `--max-windows` and ctx > N, checked against a reference plan; 2000 random plans in the unit test | windows, scored, forwarded, eval_window ranges and window NLL sums all exact |
| Determinism | CPU: identical metrics across runs and across `--chunk 16` / `64` (bitwise). Metal: bitwise run to run (ppl 9080 tokens; MCQ 12 items). |
| CPU vs Metal, metal-shaped model, 404 tokens, ctx-len 128 | exact config (`--dense bf16 --lm-head bf16 --dense-wide off --mma-dense off`): rel Δ mean NLL 4.0e-7. Defaults: 5.9e-6. MCQ per-choice worst rel Δ 1.2e-5. |
| Quant variants on CPU, Δ mean NLL vs defaults. Random weights, so this only shows the gate can see quantization. | `--dense bf16` −1.8e-2; `--lm-head bf16` +2.5e-4; `--dense-skip none` +9.5e-2; `--dense bf16 --lm-head bf16` −1.7e-2 nats |
| MCQ bookkeeping | accuracy, accuracy_norm, ties, confusion, histograms, margins and per-token NLL recomputed from the `eval_item` events. An answer key built from a first run's argmin gives accuracy 1; argmax gives 0. |
| SIGINT | exit 130, `interrupted`, partial result over the 13 / 127 completed windows |

**Gap:** on the random synthetic model, top-1 is ≈ 0 and greedy output is mostly special ids,
which have no text form. So the end-to-end top-1 comparison against the oracle is 0 == 0. The
top-1 logic itself (argmax == target, first-max tie rule, skipped rows) is covered by the unit
tests.

## 5. Cost / time model for real weights (estimates; the parent measures)

Inputs:
- Teacher-forced eval forwards exactly the prefill chunks. Prefill on Metal is about **275 tok/s**
  (512 tokens ≈ 1.9 s). `REPORT-prefill-mma.md` measured code-512 at 1.50 s, about 340 tok/s,
  with a restored snapshot.
- Load is about 5–10 s with a warm page cache. `REPORT-startup.md` has the init event at 4.3 s;
  the int8 dense quantization adds its `dense_quant.quant_ms`, which the summary reports.

Extra work per 64-token chunk compared with prefill:
- (a) The lm-head readout runs for all 64 rows instead of one. That is about 51 GMAC on the int8
  head, a few ms to ~15 ms depending on the kernel path.
- (b) 64 × 262144 f32 logits (64 MiB) land in host memory.
- (c) The log-softmax runs over 16.8 M logits on 8 CPU threads, roughly 5–10 ms. It runs after
  the forward and is not overlapped with the GPU (see gaps).

Estimated overhead over plain prefill: **+5–20 %**.

| run | forwarded tokens | estimate |
|---|---:|---:|
| `corpus_en.txt` (~3.0–3.3K tokens; real count unknown here), ctx-len 2048, disjoint: 2 windows | ~3.1K | ~11–14 s eval + load ≈ **20–25 s** |
| 4K-token corpus, disjoint | 4K | ~15–18 s eval |
| same with `--stride 1024` (ctx 2048) | ≈ 2× | ≈ 2× |
| same with `--stride 512` | ≈ 4× | ≈ 4× |
| MCQ smoke (12 items, ~20-token contexts, 4 choices of 1–4 tokens) | ~350 | each choice is a 1–3-token forward, decode-like (~25–45 ms) → ≈ 0.3–0.5 s / item → **~5 s** + load |
| `tools/eval_quality.sh --mcq --compare` | 4 processes | ≈ **1.5–2 min** in total, each run paying its own load |

Notes on windowing:
- Sliding windows cost about `ctx_len / stride` times the disjoint cost.
- Later positions in a window cost a little more, because DSA attends over a longer prefix. On
  synthetic CPU, 2048-token windows ran at ~580 tok/s against ~950 for 512-token prefill.
- **Below 2048 keys the DSA indexer selects every key.** So `--ctx-len 2048` never exercises sparse
  top-k selection or the int8 `idx_k` quantization (`REPORT-dense-quant.md` §6). Run a
  `--ctx-len 4096` variant on a corpus longer than 4K tokens to cover them.

Memory: the model's usual RSS (~24–32 GB) plus the 64 MiB logits block. The summary reports
`peak.rss` and `peak.footprint`.

## 6. Baseline to record (parent; fill from the summaries)

Same corpus, ctx-len 2048, Metal. A dash means not measured yet.

| variant | flags | ppl | mean NLL | bpb | top-1 | MCQ acc | MCQ margin | tok/s |
|---|---|---|---|---|---|---|---|---|
| base (int8 dense, int8 head, router exact, mma ≥16) | defaults | – | – | – | – | – | – | – |
| dense bf16 | `--dense bf16` | – | – | – | – | – | – | – |
| lm head bf16 | `--lm-head bf16` | – | – | – | – | – | – | – |
| exact weights | `--dense bf16 --lm-head bf16` | – | – | – | – | – | – | – |
| exact + legacy kernels | `--dense bf16 --lm-head bf16 --dense-wide off --mma-dense off` | – | – | – | – | – | – | – |
| mma off | `--mma-dense off` | – | – | – | – | – | – | – |
| router int8 too | `--dense-skip none` | – | – | – | – | – | – | – |
| dense4 (when the flag lands) | `--variant dense4="--dense4"` | – | – | – | – | – | – | – |
| long context | `--ctx-len 4096` on a > 4K-token corpus | – | – | – | – | – | – | – |

Two rows anchor the scale:
- **exact + legacy kernels** is the closest the engine gets to the bf16 reference.
- **exact weights** differs from it only by fp32 reassociation, which flips MoE routing at
  near-ties. Its Δ mean NLL against the legacy row is the **noise floor** that any gate threshold
  must clear.

## 7. Using it as a regression gate

```
# record a baseline once (keep the JSON somewhere stable)
tools/eval_quality.sh --mcq --compare
cp build/eval-runs/<stamp>/ppl_base.json build/eval-baseline/ppl_base.json

# gate a later build: exit 3 when mean NLL rises > 0.2 % vs the baseline
tools/eval_quality.sh --baseline build/eval-baseline/ppl_base.json --gate 0.002
# gate a quantization change against bf16 in the same run
tools/eval_quality.sh --compare --gate 0.01
```

How the gate works:
- It compares `mean_nll` (relative): base vs `--baseline`, and base vs the bf16 run when
  `--compare` is given.
- A baseline with a different corpus, ctx-len, stride or scored-token count is refused (exit 4).
- Exit codes: 0 ok · 1 a run failed · 2 usage error or weights missing · 3 gate failed · 4 baseline
  not comparable.

Choosing the threshold:
- The engine is deterministic: the same binary and flags give bitwise-identical numbers.
- Any change that moves the result is therefore a real change of the function computed.
- Set `--gate` at 2–3× the reassociation noise floor from §6.
- Track the MCQ `mean_margin` / `mean_nll_correct` rather than the 12-item accuracy, which moves in
  steps of 8.3 %.

## 8. Gaps

- **No real-weight numbers in this round** (hard gate). The cost model in §5 is an estimate, and
  the §6 table is empty.
- **No truthfulness or knowledge benchmarks.** `mcq_sample.jsonl` is a 12-item smoke set: 1 item is
  ±8.3 % accuracy, and the binomial standard error at p ≈ 0.9 is about ±9 %. Real MMLU /
  ARC-style sets need user-supplied JSONL (format in `tools/eval_data/README.md`). No dataset
  loader is shipped.
- **MCQ NLL bias.**
  - The summed NLL favours short continuations. `accuracy_norm` (per byte) and the letters format
    are the mitigations.
  - The letters format measures the model's ability to answer with a letter. That is a different
    skill from cloze.
  - Neither format uses the chat template, so a chat/reasoning model (`[THINK]`) is measured as a
    raw-text language model, not in its deployed chat mode.
- **Tokenizer and specials.**
  - Special-token strings in a corpus are scored as plain text.
  - BOS is added per window; no EOS is added.
  - Context and continuation are tokenized separately. That can differ from joint tokenization at
    the boundary for some scripts; the pre-tokenizer splits at the leading space for Latin text.
- **Memorized corpus.** The shipped corpus, the US Constitution, is almost certainly in the
  training data. Its absolute perplexity is low; use it for deltas, and add unseen text for
  absolute quality.
- **First token of each window.** It is predicted from BOS only and is included in the score. This
  inflates perplexity slightly compared with the sliding protocol, consistently across runs.
  Compare only runs with the same ctx-len and stride.
- **Scoring is serial with the GPU.** CPU log-softmax and top-1 run after each chunk's forward
  returns. Pipelining them with the next chunk would hide roughly the §5 (c) cost.
- **One slot.** No batching of windows or MCQ items across slots.
- **No `--dense4` on this branch.** The issue names it, but it is not merged here.
  `--variant dense4="--dense4"` works once it exists.

## 9. Tests run (all rc 0, final code)

| suite | result |
|---|---|
| `tests/run_eval.sh all` | unit 10/10 (2076 checks) ×2; integration opt 13/13 (363 checks), san 10/10 (322 checks) |
| `tests/run_diag.sh all` | 13/13 (647 checks); san 8/8 (282 checks) |
| `tests/run_metal.sh all` | 25/25 (261 checks) ×2 |
| `tests/run_orchestrator.sh all` | 21/21 (324 checks) ×2 |
| `make test-router` | 29/29 (553 checks) |
| `make -f tests/kvsam.mk test-kvsam test-kvsam-san` | 19/19 (18628 checks) ×2 |
| `tests/run_serve.sh all` | unit 11 tests (490 checks) + integration 15/15 (178 checks), opt and san |
| `make -f tests/diag.mk nemo nemo-san` | builds, `-Werror` (both rebuilt by the runners above from the final sources) |

## Parent run

```
cd ~/nemo-engine-eval
make -f tests/diag.mk nemo
tools/eval_quality.sh --dry-run --mcq --compare          # inspect the 4 commands
tools/eval_quality.sh --mcq --compare                    # ppl + mcq, int8 defaults vs --dense bf16
# optional rows of §6, one process each (all through the lock):
tools/eval_quality.sh --variant exact="--dense bf16 --lm-head bf16" \
    --variant legacy="--dense bf16 --lm-head bf16 --dense-wide off --mma-dense off" --mcq
```
Results go to `build/eval-runs/<stamp>/`: `{ppl,mcq}_<variant>.json` summaries, `.jsonl` event
logs, and the delta table on stdout.

## Parent real-weight baseline (2026-12-18, Metal, this Mac; `tools/eval_quality.sh --mcq --compare`)

```
perplexity: tools/eval_data/corpus_en.txt | 2874 tokens, 13592 bytes | ctx-len 2048, stride 2048
variant  status   ppl    mean_nll  bpb     top1    scored  windows  tok/s  load_s  d_nll%   config
base     ok     1.0470    0.04596  0.0140  0.9920   2874   2       262.7  3.3     +0.000   dense=int8 skip=router lm_head=int8 mma=16
bf16     ok     1.0469    0.04581  0.0140  0.9923   2874   2       225.6  12.5    -0.340   dense=bf16 skip=router lm_head=int8 mma=16

multiple choice: tools/eval_data/mcq_sample.jsonl | 12 items, cloze, 0-shot
base     ok  acc 1.000  12/12  ties 0  nll_corr 0.8186  margin +7.3534
bf16     ok  acc 1.000  12/12  ties 0  nll_corr 0.8128  margin +7.3101
gate: base mean NLL vs bf16: +0.3412% (report only)
```

Caveats: the shipped 2.9K-token corpus and 12-item MCQ are smoke/baseline data (very low PPL — the text is largely memorized by the model, top-1 99%); they demonstrate the harness and give an int8-vs-bf16 regression anchor (int8 dense + int8 lm-head costs +0.34 % mean NLL, spacing/accuracy unchanged), not a general quality score. Real quality numbers need a larger held-out corpus / MCQ set supplied by the user (same CLI). Real-weight timing here: 2,874 tokens teacher-forced in 16 s (262.7 tok/s prefill incl. load).
