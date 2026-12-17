# n4-v6 tokenizer port — REPORT

Branch `tok-n4v6`. Deliverables:

| Path | What |
|---|---|
| `src/tokenizer/nemo_tokenizer.hpp/.cpp` | C++17, std-only tokenizer (loader, pre-tokenizer, BPE, decode) |
| `src/tokenizer/unicode_tables.inc` | generated Unicode class table (2,401 ranges), committed |
| `tools/gen_unicode_tables.py` | generator for the table (dev-only, needs tiktoken) |
| `tests/test_tokenizer.py` | Python reference oracle + cross-check suite |
| `tests/tok_cli.cpp` | C++ test driver used by the suite |
| `Makefile` | `make` builds `build/tok_cli` (clang++); `make test` runs the suite; `make venv` installs the test-only Python deps |

No weights or safetensors were opened. The only model file read was `tekken.json`, and all test text is synthetic.

## 1. What tekken.json turned out to be

**tiktoken-style rank BPE, not a merges list.** Top-level keys: `config`, `vocab`, `special_tokens`, `image`, `model_settings_builder`.

- `config`: `pattern` (the pre-tokenizer regex), `num_vocab_tokens = 262144`, `default_vocab_size = 262144`, `default_num_special_tokens = 1000`, `version = "v15"`.
- `vocab`: 261,144 entries `{rank, token_bytes (base64), token_str (null for 2,468 non-UTF-8 tokens)}`. Ranks are contiguous 0..261143, ranks 0..255 are the 256 single bytes, all byte strings are unique, and the longest token is 1,024 bytes. The rank is also the merge priority, exactly like tiktoken's `mergeable_ranks`.
- `special_tokens`: 1,000 entries `{rank, token_str, is_control}`: `<unk>`=0, `<s>`=1, `</s>`=2, `[INST]`=3, `[/INST]`=4, … `<pad>`=11, … `[THINK]`=34 / `[/THINK]`=35 (the only two with `is_control: false`), `[MODEL_SETTINGS]`=36, then `<SPECIAL_n>` fillers.
- **Id space** (mistral-common convention): ids 0..999 are special tokens, and vocab rank `r` maps to id `r + 1000`. Total: 1000 + 261,144 = **262,144**, which matches params.json `vocab_size`.
- `image` (patch 14, max 1540, merge 2) and `model_settings_builder` (reasoning_effort enum low/high/max, json_schema) are not used by the text tokenizer.

Pattern (`config.pattern`):
```
[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))      <- digits grouped in 3s, RIGHT-aligned (1234567 -> 1|234|567)
|\p{N}{1,2}                                 <- unreachable (the previous alternative always matches a digit)
| ?[^\s\p{L}\p{N}]+[\r\n/]*
|\s*[\r\n]+
|\s+(?!\S)
|\s+
```

## 2. What I implemented

**C++ (`nemo::NemoTokenizer`)**
- `NemoTokenizer(path)` reads tekken.json with a small purpose-built JSON reader that skips unused keys, plus a base64 decoder. It truncates the rank table to `default_vocab_size - num_special`, as mistral-common does. It validates that ranks 0..255 are the single bytes and that there are no duplicates. It **refuses to load** a file whose `config.pattern` differs from the pattern it implements, so a future tokenizer version can't silently mis-tokenize.
- `encode(text, add_special=false)`: `add_special` prepends `<s>`. Each pre-token piece goes through a whole-piece lookup first, then tiktoken's byte-pair merge.
- `decode(ids, keep_special=false)` returns raw bytes. Special ids are dropped by default; with `keep_special` they are emitted as their literal string. Ids out of range throw `std::out_of_range`.
- Also: `vocab_size()` (262144), `num_special_tokens()`, `bos_id()/eos_id()/unk_id()/pad_id()`, `special_id("[INST]", &id)`, `special_tokens()`, `is_special/is_control`, `token_bytes(id)`, and `pretokenize(text)` for diagnostics.
- **Pre-tokenizer:** a hand-compiled matcher for this exact regex, applied find_iter-style. It reproduces leftmost-first alternation and greedy quantifiers *with backtracking*:
  - the optional `[^\r\n\p{L}\p{N}]?` prefix is tried with and then without (this matters when the current char is a combining mark);
  - `A*B+` backtracks over the overlapping Lm/Lo/M classes;
  - the digit lookahead becomes "take k∈{3,2,1} so the rest of the run is ≡ 0 mod 3";
  - `\s*[\r\n]+` backtracks to the last CR/LF in the whitespace run;
  - `\s+(?!\S)` keeps the whole run at end of text and otherwise gives back one char.
  
  Every input char is covered by some alternative, so the pieces tile the input exactly. Runtime is linear in input length, and digit runs are memoized.
- **BPE:** tiktoken's `byte_pair_merge` (merge the lowest-rank adjacent pair, leftmost on ties), implemented with a min-heap keyed on (rank, start) and lazy invalidation. This is O(n log n) per piece, and it picks the same pair as tiktoken's linear scan at every step.
- **Unicode classes:** a range table of 8 flags (Lu Ll Lt Lm Lo M N White_Space) with an ASCII fast path and binary search.

**Python oracle (`RefTekken` in tests/test_tokenizer.py)**: about 70 lines. It uses the file's own pattern string through the `regex` module, plus a from-scratch tiktoken BPE loop. It is checked against **tiktoken itself**, configured exactly like mistral-common's Tekkenizer (`mergeable_ranks`, `pat_str`, `special_tokens={}`, ids + 1000). tiktoken is what production uses, so it serves as the top-level truth.

## 3. Approximation decisions

- **The regex is not approximated.** The C++ matcher implements the full pattern semantics, and the suite (including the adversarial fuzz) shows zero disagreements with both the oracle and tiktoken. No simplified pre-tokenizer or Python-side fallback was needed.
- **Unicode version is the one real choice.** mistral-common runs the pattern through tiktoken's Rust `fancy-regex`/`regex`, whose tables are **Unicode 16** (probed: U+1C89, added in 16.0, is `\p{L}`). Python here has Unicode 17 (`unicodedata` 17.0.0, `regex` 2026.12.10), and the two disagree on **17,560 code points**, all assigned after Unicode 16 (e.g. U+107BB.., U+11DE0.., U+16EA0..).
  - I generated the C++ table **by probing tiktoken**: a byte-level `tiktoken.Encoding` with a single-class pattern encodes every scalar value, and since find_iter skips non-matches, decoding gives the exact membership set. The C++ port therefore follows production (tiktoken), not Python's `regex`.
  - The random-string test excludes those 17,560 code points, because the Python oracle legitimately differs there. A dedicated test (`test_unicode_version_edge`) checks the C++ port against tiktoken on 160 strings built from them.
  - When tiktoken upgrades its Unicode tables, rerun `make unicode-tables`.
- **`\s` is Unicode White_Space** (25 code points; it does *not* include U+001C–U+001F, unlike Python `str.isspace`). Confirmed identical in tiktoken and `regex`.
- **Invalid UTF-8** (which tiktoken can't receive, since Python str can't hold it): each bad byte is treated as one "other" character (not letter, digit or space). The pieces still tile the input, so `decode(encode(x)) == x` for arbitrary bytes. This is tested; there is nothing upstream to compare against.
- **Special-token strings in text are plain text** (`"[INST]"` is encoded with normal vocab tokens), matching mistral-common's `special_tokens={}`. To build chat prompts, call `special_id()` and splice the ids in yourself.
- **`add_special` = BOS only**, which is the prompt convention. EOS is available via `eos_id()`.
- **`decode` returns raw bytes** (`std::string`), not lossy UTF-8. That is what an inference engine needs for streaming, since a token can end mid-character. tiktoken's Python `decode` would apply `errors="replace"`; the oracle compares bytes.

## 4. Test results (verbatim, `make test`, release build)

```
.venv/bin/python tests/test_tokenizer.py
tekken.json: /Users/razvan-constantinbotezatu/Downloads/NemoChonkNano/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL/tekken.json
python 3.15.2, unicodedata 17.0.0, regex 2026.12.10, tiktoken yes
cases: 215 (15 fixed + 200 random); tokens: 10900; random alphabet: 6767 chars (17560 Unicode-version-split cps excluded)
cpp: load 127 ms; encoded 215 records, 44408 bytes -> 10900 ids in 3.4 ms (13.1 MB/s)
PASS test_vocab_size
PASS test_oracle_matches_tiktoken
PASS test_cpp_matches_reference
PASS test_cpp_matches_tiktoken
PASS test_roundtrip
PASS test_determinism
PASS test_add_special
PASS test_specials_not_parsed_from_text
PASS test_unicode_version_edge
PASS test_adversarial_fuzz
PASS test_invalid_utf8_roundtrip
11/11 passed
exit=0
```
Toolchain: Apple clang 21.0.0, `-std=c++17 -O2 -Wall -Wextra -Wpedantic`, with no warnings.

What the tests cover:
- **Fixed corpora:** English prose, Romanian (comma-below Ș/Ț, cedilla Ş/Ţ, „” quotes), CJK (zh/ja/ko, fullwidth), digit grouping (1–20 digits, decimals, Arabic-Indic, Devanagari, Roman numerals, superscripts), emoji (ZWJ families, flags, skin tones, keycaps), the empty string, whitespace edge cases (CRLF, NBSP, U+3000, U+2028, trailing runs), code, combining marks (including a string-initial mark), special-token literals, and 3,000/2,000/1,000/800-char runs.
- **Random strings:** 200 strings built from vocab token strings plus the vocab's 6,767-character alphabet, with whitespace and digits mixed in.
- **Adversarial fuzz:** 3,000 strings over a 46-element alphabet chosen to sit on class boundaries.
- **Invalid UTF-8:** 106 byte blobs, round-trip only.
- **Checks applied:**
  - C++ == oracle, and C++ == tiktoken, on every valid-UTF-8 input;
  - oracle == tiktoken;
  - `decode(encode(x)) == x` for both implementations;
  - determinism within a process (encode twice) and across processes (two CLI runs);
  - `vocab_size == 262144` from both the file and the C++ object;
  - special ids <unk>=0, <s>=1, </s>=2, <pad>=11; `encode(x, true)[0] == 1`.

Extra verification beyond the suite (run by hand, not part of `make test`):
- **Mutation check.** Each of these deliberate bugs makes the suite fail:
  - left-aligned digit grouping (3 tests fail);
  - dropping the no-prefix retry (4 tests fail);
  - dropping the `\s+(?!\S)` give-back (3 tests fail);
  - rightmost BPE tie-break (3 tests fail).
  
  Removing the whole-piece fast path is *not* detected, and can't be: I checked that **every** multi-byte vocab token is reachable by plain BPE (0 of 261,144 unreachable). For n4-v6 the fast path is a pure optimization with identical output. It is kept for tiktoken fidelity.
- **ASan + UBSan** build: 11/11 pass, no reports.
- **Scaling on 1 MiB inputs** (C++): mixed text 44 MB/s, 1 MiB `a` 8 MB/s (a single 1 MiB BPE piece), 1 MiB spaces 6 MB/s, digits 146 MB/s, newline/space mixes 16 MB/s. The mixed text and 1 MiB `a` match tiktoken exactly. For the others, round-trip holds at 1 MiB and output matches tiktoken at 32 KiB. **tiktoken itself panics** (`fancy-regex StackOverflow`) on a 1 MiB space run; the C++ port has no such limit, because its matcher isn't recursive.
- Load time is about 120 ms (33 MB JSON parse, base64, hash build).

## 5. Known gaps

- **No special-token parsing from text** (by design, matching upstream). Chat templating (`[INST]…[/INST]`, `[SYSTEM_PROMPT]`, tool calls, `[MODEL_SETTINGS]`/reasoning_effort) is not implemented; that belongs to a separate prompt builder.
- **The pattern is hard-wired.** A tekken.json with a different `config.pattern` is rejected rather than interpreted, so a new pattern needs a new matcher.
- **Unicode tables are pinned to tiktoken 0.14.0 (Unicode 16).** If mistral-common moves to a tiktoken built on newer Unicode, regenerate with `make unicode-tables`. The difference only affects code points first assigned in Unicode 17.
- **The test suite needs `regex` (oracle) and optionally `tiktoken`** in `./.venv` (`make venv`; installed with no pip cache so nothing outside the worktree is touched). The C++ build itself has zero dependencies. The suite is a plain script (`make test`); its `test_*` functions are pytest-compatible, but pytest isn't installed here and wasn't exercised.
- **No golden ids from upstream mistral-common** (not installed). Equivalence rests on tiktoken configured identically to mistral-common's Tekkenizer. I believe that configuration is faithful, but I haven't verified it against the mistral-common source here.
- The `image` / `model_settings_builder` sections are parsed past and ignored (vision tokenization is out of scope).
- Memory: about 6 MB token blob plus a hash map of 261k `string_view`s. The JSON text (33 MB) is freed after the constructor returns.
