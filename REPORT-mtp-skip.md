# REPORT — Lever 2: skip the MTP head during prefill

Branch `mtp-prefill-skip`. Base: 8827cc3. Every real-weight run went through `tools/realrun_lock.sh`, one at a time. Weights dir read-only.

## TL;DR

- **The brief's premise was wrong, and that matters.** The 511 prefill `mtp` calls in `logs/20261218-003842` came from a run with **MTP on**, not off:
  - That run was built at 35bd908. There the default was `--mtp auto` (`src/main.cpp:70`, `std::string mtp = "auto"`).
  - The run did not pass `--mtp`. Its summary shows `MTP | present True, depth 3, enabled True`.
  - With `--mtp off` (the default since ed8a277), prefill **never** ran the MTP head. A debug log of a 512-token bench at HEAD shows **0** prefill `mtp` calls.
  - So the expected "16.2 s → 13.4 s with mtp off" cannot happen. That path has no MTP work to remove.
  - The 2.8 s belonged to the `--mtp on|auto` path. It also carried a second waste: about 0.9 s of all-row logits.
- **Fix.** The MTP-on prompt catch-up and `commit_draft` now only write the MTP KV/indexer rows (new `NemoModel::mtp_append`). They no longer run the MTP FFN/MoE + `mtp_norm` + 262k-vocab readout, whose outputs were thrown away. Prefill also no longer asks for `[64 × 262k]` logits per chunk when it uses one row.
- **Measured (512-token prompt, interleaved A/B, 2 runs each):**

  | mode | prefill before | prefill after | change |
  |---|---|---|---|
  | `--mtp on` | 15,846 / 16,107 ms (32.3 / 31.8 tok/s) | 12,336 / 12,469 ms (41.5 / 41.1 tok/s) | **−3.57 s (−22%)** |
  | `--mtp off` | 11,706 / 11,630 ms | 11,594 / 11,646 ms | none (no code change on this path) |

  Prefill `mtp` with MTP on: **511 calls / 3,566 ms → 8 calls (511 rows) / 156 ms**.
- **Outputs unchanged, bitwise:**
  - The new guard (CPU + Metal) shows the MTP rows, logits, hidden state and main caches are bitwise equal to the old algorithm.
  - Test transcripts are byte-identical before and after, timings aside.
  - The fixed-seed real-weight `chat` reply is identical with `--mtp off` and `--mtp on`. The MTP-on run also has the same draft stats (75 drafted / 22 accepted).

## 1. Code path (where the MTP head ran on prompt tokens)

The CLI picks the prefill path in `Generator::start` (`src/main.cpp:579`):

- `--mtp off` → `m.prefill(rest, 0)` (`src/main.cpp:597`) → `NemoModel::prefill` (`src/core/model.cpp:927`). This calls `forward(chunk, nullptr, nullptr)` per chunk and reads out the last row only (`model.cpp:912`). **No MTP head.** Nothing to skip.
- `--mtp on|auto` → `sess_->start(prompt, sampler_)` (`src/main.cpp:583`) → `MtpSession::start`. Before this change (HEAD `src/core/model.cpp:1045-1063`):
  ```cpp
  for (const TokenRange& r : chunk_ranges(...)) {
      m_.forward(prompt.data() + r.begin, int(r.n()), slot_, &lg, &hid);    // :1053  all-row logits [64 x 262144]
      all_h.insert(all_h.end(), hid.begin(), hid.end());
  }
  ...
  for (size_t p = 1; p < prompt.size(); ++p)                                // :1061  n-1 = 511 calls
      m_.mtp_step(slot_, all_h.data() + (p - 1) * D, prompt[p], ml.data(), mh.data());
  ```
  Each `mtp_step` (`model.cpp:983`) runs:
  - the full head: `[norm_e(e); norm_h(h)]` → `mtp_linear` → `attn_norm` → DSA mixer
  - FFN: the **MoE** with shortcut, routed experts at arena layer 72, plus the shared expert
  - `mtp_norm`
  - the **262,144 × 3,072 readout** (`logits_of`)

  The catch-up writes `ml`/`mh` and never reads them. The only lasting effect is the row appended to the MTP KV + indexer cache.
- Same waste in decode: `MtpSession::commit_draft` (HEAD `model.cpp:1096`) re-derives the accepted rows with full `mtp_step` and drops `lg`/`hn`.

About the brief's "drafting only needs the boundary state": not true for this head. It has its own DSA attention over its own KV. A draft at row L−1 attends over the MTP rows of all earlier positions. Dropping the prompt rows would change every draft distribution, and with T > 0 the transcript. So the rows stay. Only the work whose outputs are discarded goes.

## 2. Change

`src/core/model.cpp`, `src/core/model.hpp` (+ tests). No defaults touched.

1. **`NemoModel::mtp_append(slot, h, tokens, n)`** (`model.cpp:1043`): cache-only MTP rows.
   - Runs only what a row's K/V and indexer key depend on: embed + copy h → per-row `norm_e`/`norm_h` (as n=1 calls, the same calls `mtp_step` made) → `mtp_linear` → `attn_norm` → `dsa_mixer` (writes K/V + indexer rows; its attention output is dropped).
   - Skips the FFN/MoE, `mtp_norm` and the readout.
   - Batched over n rows. This is bitwise per row: `matmul` is a per-row matvec on both backends (CPU loops `ref::matvec` per row; Metal grid `(rows/NSG, n)`), and norms and KV/indexer appends are per-row.
   - Profiled as one `mtp` layer event with `n` = rows.
2. **`MtpSession::start`** (`model.cpp:1089`):
   - Per chunk: `forward(..., nullptr, &hid)`. The last-row readout is the same per-row matvec, so the first token comes from `last_logits()`, bitwise.
   - Then `mtp_append` of that chunk's rows (row p−1 = (h_{p−1}, x_p), p = 1..n−1).
   - Bonus: the 512 × 3 KB hidden-state buffer (`all_h`) is gone, since rows are appended chunk by chunk.
3. **`MtpSession::commit_draft`** (`model.cpp:1133`): `mtp_truncate` + one `mtp_append` of the k accepted rows, instead of k full `mtp_step`s.
4. Accessors: `last_logits()` (the logits buffer the last forward already fills); `mtp_kv()` / `mtp_indexer()` (const, for the test).

## 3. Measurements (real weights, Metal, M5 Max)

Command (the `on` runs swap the `--mtp` value):

```
tools/realrun_lock.sh build/nemo.{base,new} bench --weights-dir /Users/razvan-constantinbotezatu/nemo-engine/weights --backend metal --mtp {off,on} --prompt 512 --tokens 16 --log-level debug --kernel-events off --log-file /tmp/mtpskip-{base,new}-bench-{off,on}.jsonl
```

`build/nemo.base` = HEAD 8827cc3. `build/nemo.new` = this change. Same build flags (`make -f tests/diag.mk nemo`).

### 3.1 Debug-log runs (layer table from the JSONL; `calls` = layer events, `rows` = Σ n)

Before, `--mtp off`: `prefill 13872.1 ms (36.9 tok/s)`. This was the first run of the session, with a cold arena; see the A/B in 3.2.
| phase | kind | calls | rows | total ms | p50 ms |
|---|---|---|---|---|---|
| prefill | moe | 224 | 14336 | 13132.1 | 28.432 |
| prefill | readout | 8 | 512 | 721.5 | 91.118 |
| prefill | **mtp** | **0** | — | — | — |

Before, `--mtp on`: `prefill 17830.2 ms (28.7 tok/s)`
| phase | kind | calls | rows | total ms | p50 ms |
|---|---|---|---|---|---|
| prefill | moe | 224 | 14336 | 12689.4 | 27.832 |
| prefill | **mtp** | **511** | 511 | **3566.0** | 5.497 |
| prefill | readout | 8 | 512 | **1558.7** | 195.034 |

After, `--mtp on`: `prefill 12647.2 ms (40.5 tok/s)`
| phase | kind | calls | rows | total ms | p50 ms |
|---|---|---|---|---|---|
| prefill | moe | 224 | 14336 | 11861.4 | 27.189 |
| prefill | **mtp** | **8** | 511 | **156.0** | 19.393 |
| prefill | readout | 8 | 512 | **618.6** | 77.585 |

After, `--mtp off`: `prefill 11669.1 ms (43.9 tok/s)`. 0 prefill `mtp` calls; readout 8 calls / 614.1 ms.

Verbatim prefill `mtp` events after the change (one per chunk; `n` = rows; the last chunk has 63 rows because row p needs x_{p+1}):
```
{"t":8466528,"ev":"layer","lvl":"debug","fwd":1,"phase":"prefill","blk":-1,"id":-1,"kind":"mtp","n":64,"us":20076}
...
{"t":15889113,"ev":"layer","lvl":"debug","fwd":8,"phase":"prefill","blk":-1,"id":-1,"kind":"mtp","n":63,"us":20068}
```

Readout per call (host time):
- MTP on, before: 195 ms. That chunk computed `[64 × 262144]` logits.
- After: 78 ms, the same as the MTP-off path.

The remaining 78 ms is mostly the end-of-forward `sync_all()` waiting for the GPU tail. It falls inside the readout scope; it isn't the matvec.

### 3.2 Interleaved A/B (`--log-level warn`, same lock, alternating binaries)

```
ab1 base mtp-off: bench: backend metal | prompt 512 tok, prefill 11705.8 ms (43.7 tok/s) | generated 16 tok in 15 steps, decode 581.8 ms (25.78 tok/s)
ab1 new mtp-off: bench: backend metal | prompt 512 tok, prefill 11594.0 ms (44.2 tok/s) | generated 16 tok in 15 steps, decode 660.7 ms (22.70 tok/s)
ab1 base mtp-on: bench: backend metal | prompt 512 tok, prefill 15846.1 ms (32.3 tok/s) | generated 16 tok in 15 steps, decode 2105.1 ms (7.13 tok/s)
ab1 new mtp-on: bench: backend metal | prompt 512 tok, prefill 12336.1 ms (41.5 tok/s) | generated 16 tok in 15 steps, decode 2190.1 ms (6.85 tok/s)
ab2 base mtp-off: bench: backend metal | prompt 512 tok, prefill 11629.7 ms (44.0 tok/s) | generated 16 tok in 15 steps, decode 636.3 ms (23.58 tok/s)
ab2 new mtp-off: bench: backend metal | prompt 512 tok, prefill 11646.2 ms (44.0 tok/s) | generated 16 tok in 15 steps, decode 573.6 ms (26.15 tok/s)
ab2 base mtp-on: bench: backend metal | prompt 512 tok, prefill 16107.0 ms (31.8 tok/s) | generated 16 tok in 15 steps, decode 2159.1 ms (6.95 tok/s)
ab2 new mtp-on: bench: backend metal | prompt 512 tok, prefill 12469.3 ms (41.1 tok/s) | generated 16 tok in 15 steps, decode 2182.7 ms (6.87 tok/s)
```

- **MTP on:** mean 15,977 → 12,403 ms. **−3,574 ms (−22.4%)**, 32.0 → 41.3 tok/s.
- This matches the removed work: about 3.4 s of `mtp`, plus about 0.9 s of all-row readout, minus the 156 ms of the new rows. The rest of the gap is MoE-streaming noise.
- **MTP off:** 11,668 vs 11,620 ms, i.e. noise. The 13.9 s in 3.1 was a cold-arena first run; its whole excess is in `moe`.
- The 16.2 s / 31.5 tok/s live-run baseline was the MTP-on path at 35bd908. The same comparison now: **16.0 s → 12.4 s**.
- Decode in this bench is unchanged by design. Acceptance was 0 here, so `commit_draft` appended 0 rows.

### 3.3 Fixed-seed real-weight `chat` (captured before the change, then after)

```
printf 'Explain in two sentences why the sky is blue.\n/quit\n' | tools/realrun_lock.sh build/nemo.{base,new} chat --weights-dir .../weights --backend metal --mtp {off,on} --seed 7 --max-tokens 48 --reasoning-effort low --log-level warn --kernel-events off
```

| mode | reply text before vs after | stats before | stats after |
|---|---|---|---|
| `--mtp off` | **identical** (`cmp` of the reply line) | 48 tok, 47 steps | 48 tok, 47 steps |
| `--mtp on` | **identical** | 48 tok, 25 steps, drafted 75, accepted 22, acc 0.2933 | 48 tok, 25 steps, drafted 75, accepted 22, acc 0.2933 |

- MTP-on reply (both builds): `[THINK]I'll respond in two sentences explaining why the sky is blue. Keep it concise. Explain Rayleigh scattering shorter wavelengths scatter more, violet but eyes/sun sensitivity leads blue. Two sentences exactly. Could say "Sunlight contains all visible`
- This run exercises the real head's `megatron` norm strategy (`norm_e`/`norm_h`) and its MoE (`is_moe`, `shortcut_moe`), which the synthetic models don't cover (see gaps).
- Identical draft/accept counts at T = 1 mean every draft distribution was identical too.
- Chat prefill (25 tokens), MTP on: 5,035 → 4,683 ms.

## 4. Tests

| suite | result before (HEAD) | result after |
|---|---|---|
| `tests/run_orchestrator.sh all` (opt + ASan/UBSan) | 12/12, 193 checks | **12/12, 194 checks** (opt and san) |
| `tests/run_metal.sh all` (opt + ASan/UBSan) | 11/11, 134 checks | **11/11, 138 checks** (opt and san) |
| `tests/run_diag.sh all` | **9/11, 2 failed** (pre-existing, see below) | **11/11, 512 checks; san 6/6, 173 checks** |

**Golden transcripts are byte-identical.** I exported HEAD to `build/base-src` (`git archive`) and ran the same suites there. I then diffed the outputs with timings stripped. The only differences are wall-time numbers, the Metal timing table, the new check lines and the check counts. Every transcript, MTP acceptance rate, k-histogram, re-forward count, "== golden" line and sampled-MTP line is identical. That covers greedy MTP, oracle all-accept / partial-accept rollback, sampled seeds (41,42)/(41,43), PostNorm/PreNorm chaining, and the Metal MTP transcripts == CPU.

New check lines (same on CPU, Metal raw model and Metal conditioned model, opt and san):
```
    cache-only MTP rows (15-token prompt, chunk 8): first token ==, last logits bitwise ==, last hidden bitwise ==,
      main caches bitwise ==, 14 MTP KV+indexer rows bitwise == old per-row mtp_step; commit shape (5 rows, one call) bitwise ==
```

**Pre-existing diag failure, fixed in tests only.** Commit ed8a277 flipped the default to `--mtp off` without updating `tests/test_diag.py`. Its `test_chat_mtp` asserted "MTP on by default", and `test_bench_schema` needs `mtp` layer events. At HEAD:
```
    CHECK FAILED: chat mtp: MTP on by default, drafts made
    CHECK FAILED: layer kinds complete ({'gdp', 'dense', 'dsa', 'readout', 'moe'})
9/11 tests passed, 512 checks, 2 failed
```
Both tests now pass `--mtp auto` explicitly. The default is not changed. With the fixed test file, HEAD and this change print the same `chat (MTP auto): drafted 33, acceptance 0.000`, 11/11.

## 5. Regression guards

- **`tests/mtp_append_check.hpp` → `mtp_append_matches_mtp_step`**, called from `test_mtp` (CPU, `test_orchestrator.cpp`) and from `test_metal_properties` (Metal, both synthetic models).
  - It replays the OLD algorithm on slot 1: all-row logits per chunk, then one full `mtp_step` per prompt row.
  - It requires, bitwise: the first token, last logits, last hidden, main KV/indexer/GDP caches, and all n−1 MTP KV + indexer rows.
  - It also checks the `commit_draft` shape: one `mtp_append` of 5 rows == 5 `mtp_step`s.
  - The prompt (15 tokens, chunk 8) spans a chunk boundary and a partial last chunk.
- **Mutation-checked.** Shifting the token pointer by one (`prompt.data() + r.begin` instead of `+ 1`) fails the guard (`14 MTP KV+indexer rows DIFFER`). **The existing greedy-golden MTP test still passed under that bug.** Greedy verification hides draft errors, so this guard is the one that pins the MTP cache.
- The perf effect is visible in the debug log: prefill `mtp` events should be one per chunk with `n` = rows, never ~1 per token. With `--mtp off` there are none.

## 6. Item 3: other per-chunk prefill savings (noted, not done)

- **Readout:** done as part of this lever, MTP-on path only (all-row → last-row logits, exact). The MTP-off path already read out only the last row. Its remaining non-last-chunk work is `wide_read_norm` over 64 rows, a negligible part of 614 ms; the rest is the end-of-forward GPU wait. Not worth touching.
- **Indexer:** prefill runs the DSA indexer top-k for every prompt row. That is needed: the indexer keys feed later attention, and the per-row top-k selects the sparse KV for the prompt rows' own attention. Cheap shortcuts like dense attention for rows < topk would change numerics. Prefill `dsa` is 1.3 ms total anyway, so there's nothing to win.
- Where prefill time actually goes now: `moe` = 11.0–11.9 s of about 11.6–12.4 s (95%), including the 3.3 s outlier chunk. Lever 5 (prefill expert-union batching) is the next prefill win, not MTP or the indexer.

## 7. Gaps / notes

- The synthetic test models use `norm_strategy: eagle` with a dense MTP FFN. The `norm_e`/`norm_h` branch of `mtp_append` is covered only by the real-weight chat (identical reply and draft stats with MTP on) and by construction: the same n=1 `rmsnorm` calls as `mtp_step`.
- `mtp_append` still runs the MTP DSA sparse attention whose output it drops. A KV-only entry into `dsa_mixer` would save part of the remaining 156 ms per 512 tokens. Not worth the API change now.
- The MTP-on decode win from the lighter `commit_draft` (k full MTP MoE+readout steps → one cache-only append) isn't measured here: bench acceptance was 0. In chat it is real but small at today's acceptance. Lever 1 (draft chaining) makes it matter.
- `docs/live-run-2026-12-18.md` (Finding 3 / lever 2) said the calls happened "even with MTP off". A correction note now points here.
