# Evaluation data for `nemo eval` / `tools/eval_quality.sh`

| file | what | source / license |
|---|---|---|
| `corpus_en.txt` | Perplexity corpus. The Preamble and Article I (Sections 1–10) of the Constitution of the United States. 13,592 bytes, 2,319 words, roughly 3K tokens (estimated; not measured with the real tokenizer). | Public domain (1787). Verbatim from the National Archives transcription <https://www.archives.gov/founding-docs/constitution-transcript>, which keeps the original's spelling and punctuation ("defence", "Controul", "it's"). Paragraphs are separated by one blank line; the file ends with a newline. sha256 `1fd9fd0ef02767fe9c2292c823437ee957aa21345b9f218a271f32d05850ad8c`. |
| `mcq_sample.jsonl` | Multiple-choice smoke set: 12 hand-written general-knowledge questions with 4 choices each. Answers are spread over A–D, written as both indices and letters. | Written for this repository. |

The Constitution is almost certainly in the model's training data, so its absolute perplexity is low and
says little about general quality. The corpus is meant for **regression comparisons**: the same corpus,
`--ctx-len` and `--stride` across engine versions and quantization flags. For absolute numbers, add text
the model is unlikely to have seen (see below).

## Your own corpus (`--corpus FILE`)

- Any file. Its **raw bytes** are tokenized once, with no normalization of newlines or Unicode, using
  the same tokenizer as `bench` / `chat` (`--tekken`, default `<weights-dir>/tekken.json`).
- Special-token strings in the text, such as `[INST]` or `<s>`, are encoded as plain text (mistral-common
  semantics).
- Every window starts with BOS. Every token is scored exactly once. Bits-per-byte uses the UTF-8 bytes
  of the scored tokens.
- Results are comparable only between runs with the same file, `--ctx-len` and `--stride`.
  `tools/eval_quality.sh --baseline` refuses to compare runs that differ in any of these
  (exit 4).

## Your own multiple-choice set (`--mcq FILE.jsonl`)

One JSON object per line. Blank lines are skipped, and keys other than these three are ignored:

```json
{"question": "What is the capital city of France?", "choices": ["Berlin", "Madrid", "Paris", "Rome"], "answer": 2}
{"question": "How many days are there in a leap year?", "choices": ["364", "365", "366", "367"], "answer": "C"}
```

- `question`: a string.
- `choices`: 2 to 26 strings.
- `answer`: a 0-based index, or a letter `A`–`Z` (either case).
- A malformed line stops the run before the model loads. The error names `file:line`.
- Prompt formats are exactly as in `src/app/eval.hpp`:
  - **cloze** (default): the context is `Question: <q>\nAnswer:` and each continuation is
    ` <choice>`.
  - **letters**: the choices are listed as `A. <choice>` lines and the continuations are ` A`,
    ` B`, and so on.
- `--n-shot K` uses the first K lines, with their answers, as examples in every prompt. Those lines
  are not scored.
- With only a dozen items, accuracy moves in steps of 1/12. Use `mean_margin` and
  `mean_nll_correct` from the summary as the continuous signals for a regression gate.
