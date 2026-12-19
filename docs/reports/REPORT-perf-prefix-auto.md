# REPORT-perf-prefix-auto — prefix reuse for `--spec auto` (perf audit item 1)

Branch `perf-prefix-auto` (base `main` 09ed57e). Everything here was validated on synthetic in-memory
models only. No real weights were loaded; the real-weight A/B is listed in §5 for the parent to run.

## 1. Problem and result

**Before.** The auto branch of `Generator::start` built a fresh `AutoSession` for every request.
`AutoSession::start` always called `m_.reset(slot)`, and `server/core.cpp` set
`prefix_rollback = spec == "off"`. As a result, `--spec auto` re-prefilled the whole prompt on every
serve request and every chat turn. It reported `x_nemo.prefix_path = "s"` and `reused = 0`. On a
multi-turn agent conversation of 20–37 K tokens that is a full prefill per turn.

**After.** `--spec auto` takes the same three paths as plain decode, with the same `prefix` log
events, the same `phase.reused`, `usage.prompt_tokens_details.cached_tokens` and
`x_nemo.prefix_path` values:

- **a**: the prompt strictly extends the cache. Only the tail is prefilled. This covers chat turns
  and serve turns with the reasoning splice.
- **b**: the prompt starts with the previous prompt. The engine rolls back to the snapshot taken
  right after that prompt's prefill, then prefills the rest. When the rest is empty (regenerate),
  it samples from the kept logits.
- **c**: reset and full prefill.

On CPU the resumed state is bitwise equal to a fresh prefill of the full prompt, at every chunk
size. On Metal it is bitwise equal at chunk 8. That covers:

- KV, indexer, GDP, last hidden and logits.
- MTP KV, MTP indexer and the MTP row count.
- The decoded transcript afterwards, both greedy and sampled.

The `prompt_repeat_frac` gate still scans the full prompt, and the first token is still sampled
from the last logits.

## 2. Design

### 2.1 Resume contract: `AutoSession::start(prompt, first, reuse R, logits)`

Declared at `src/core/model.hpp:786` and implemented at `src/core/model.cpp:2306`.

- **`R == 0`**: unchanged. `m_.reset(slot)`, then a full prefill (`model.cpp:2313`).
- **`R > 0`**: the slot must already hold `prompt[0, R)`:
  - `pos == R`;
  - with an MTP head, `mtp_len >= R-1` (rows beyond `R-1` are truncated, `model.cpp:2319`);
  - `last_hidden == h_{R-1}`.

  Otherwise it throws `std::logic_error`. `R > |prompt|` throws `invalid_argument`, and so does
  `R == |prompt|` without `logits`.
- **MTP rows.** The tail `[R, n)` is prefilled in `chunk_ranges(R, n-R, chunk)` (`model.cpp:2396`).
  The first chunk appends row `R-1` = (`h_{R-1}`, `prompt[R]`) in the same `mtp_append` call as its
  own rows (`append_rows`, `model.cpp:2385`). The invariant `mtp_len + pend_rows == L-2` therefore
  holds when `start` returns, exactly as after a cold start.
- **Interrupt mid-prefill.** The tracer's stop hook throws after a *completed* forward. `start` then
  still appends that chunk's MTP rows before rethrowing (`model.cpp:2406`). The slot is left at a
  resumable position, with `mtp_len == pos-1`.
- **`take_pending(h, tokens)`** (`model.hpp:793`, `model.cpp:2418`). Moves the session's deferred
  MTP rows (plain and lookup steps queue them until the next MTP propose) to the caller.

### 2.2 GDP prefix bank (path b)

Plain path b rolls back GDP with `restore_gdp` from the scratch bank (`[n, 2n)`). Under auto that
bank is useless, because `SpecTarget::verify` calls `snapshot_gdp` on every drafted step and
overwrites it. The tests carry a negative control: restoring from the scratch bank after 14 tokens
of verifies gives different logits.

- **New bank.** `EngineConfig::gdp_prefix_bank` (`model.hpp:209`, default off) allocates a third
  GDP bank `[2n, 3n)` (`model.cpp:884`).
- **Snapshot and restore.** `snapshot_prefix` / `restore_prefix` (`model.cpp:1981`, `:1990`) copy
  GDP and the last hidden between the live bank and that third bank. `restore_prefix` also
  invalidates the capture cache. Without the bank both functions throw `logic_error`, and
  `prefix_snapshots()` reports which case applies (`model.hpp:482`).
- **When it is allocated.** Only for `serve` + `--spec auto` (`engine_host.cpp:584`). Chat never
  needs path b, because its turns are strict extensions. `core.cpp:517` enables `prefix_rollback`
  for auto exactly when the model has the bank.
- **Memory.** One more GDP copy per KV slot:
  - real model: 31,653,888 B = 30.2 MiB per slot (REPORT-kvsam). The often-quoted 63.3 MB is the
    existing 2-bank total;
  - synthetic test model: +114,688 B per slot;
  - unchanged for `off`, `mtp`, `lookup`, and for every chat or bench run.

### 2.3 Host-side state (`src/app/engine_host.{hpp,cpp}`)

- **`Engine::CachedMtp cached_mtp`** (`engine_host.hpp:275`). `valid` means the MTP rows of
  `cached` were built by auto and are complete up to the deferred rows parked in
  `pend_h` / `pend_tok`.
  - serve creates one `Generator` per request. `~Generator` → `park_auto()` (`engine_host.cpp:935`)
    moves the session's deferred rows here. This is host memory only, with no GPU work: at most
    511 rows × `dim` floats plus ids. The rows would otherwise be lost, because they are flushed at
    most every 512 rows.
  - chat keeps one `Generator`; `start_auto` parks the previous turn's rows first
    (`engine_host.cpp:1099`).
  - `reset_cache` clears it (`engine_host.cpp:358`).
- **`Snapshot::prefix_bank`** (`engine_host.hpp:267`) records whether the snapshot is in the prefix
  bank (auto) or the scratch bank (plain).
- **`Generator::start_auto`** (`engine_host.cpp:1094–1184`):
  - **Path a** (`:1107`). Needs `cached_mtp.valid`, `reuse == |cached|` and `0 < reuse < |prompt|`.
    It appends the parked rows (`mtp_append`), then checks `pos == reuse` and `mtp_len >= reuse-1`.
  - **Path b** (`:1117`). Needs:
    - `prefix_rollback` and an auto snapshot (`prefix_bank`, no embedding overrides);
    - the prompt starts with `snap.ids`;
    - `pos >= L` and `mtp_len >= L-1`.

    It then runs `truncate(L)` + `restore_prefix` + `mtp_truncate(L-1)`. It logs the same
    `prefix {cached, common, action:"rollback", to}` event as plain.
  - **Path c** (`:1132`). Otherwise logs `prefix {action:"reset"}` when something was cached, and
    `AutoSession::start(reuse 0)` resets the slot.
  - **After the start** (`:1171`). `cached = prompt`, `cached_mtp.valid = true`. In serve, it takes
    `snapshot_prefix` and keeps `snap.logits = last_logits` for the next request's path b (or
    regenerate).
  - **Failures** (`:1154–1169`). `diag::Interrupted` keeps `cached = prompt[0, pos)` when the MTP
    rows cover it; any other exception drops the cache.
- **`Generator::step`** (auto, `engine_host.cpp:1201`). Extends `cached` with the forwarded tokens
  (`seq_[0, size-1)`), as the plain path's `push_back` does. A cancelled or finished request
  therefore leaves `cached == prompt + gen[0, k-1)`, and the next turn is path a.
- **Cross-mode.** `mtp` / `lookup` starts drop the cache (`drop_cache`, `engine_host.cpp:969`).
  - A plain start sets `cached_mtp = {}` (`:997`): plain forwards build no MTP rows, so a later auto
    start after plain is cold.
  - auto → plain still reuses: plain needs only KV / GDP. Its path b restores from the prefix bank
    when the snapshot came from auto (`:1016`).
- **`--spec off` behaviour is unchanged.** The only differences are the two `prefix_bank` lines,
  and they are no-ops when auto never ran.

### 2.4 Server (`src/server/`)

- **`core.cpp:517`**: `prefix_rollback = spec == "off" || (spec == "auto" && m->prefix_snapshots())`.
- **`session.hpp:174`**: `Slot` carries `cached_mtp`.
  - `session.cpp:242–251` swaps it with the active slot, with `cached` / `snap`.
  - `session.cpp:176`, `:190` clear it on reset.
- **Prefill cancel** (`session.cpp:326`). Under auto, `cached` is kept as `Generator::start` left it,
  if `cached_mtp.valid && |cached| == pos`; otherwise `reset_cache()` (minimal change; plain is
  unchanged).
- **Decode cancel.** The stop predicate fires only in the prefill phase, so decode cancels happen
  between steps, where `cached` is consistent. Decode errors still `reset_cache()`.

### 2.5 Telemetry, docs, GUI

- **JSON keys are unchanged.** For auto, `x_nemo.prefix_path` is now `a` / `b` / `c` instead of `s`,
  and `phase.reused` / `cached_tokens` are non-zero on reuse. `s` remains for `mtp` / `lookup`. No
  GUI code consumes `prefix_path` (grep).
- **`docs/serve-api.md`**: the `prefix_path` row (`:139`) and the `model.spec` row (`:490`), which
  states the +30.2 MiB per slot.
- **`docs/design-gui-app.md`**: the "Prefix reuse" row (`:17`) and an update note after §5.4.3
  (`:386`).
- **GUI.** The `model.spec` warning now names only `mtp` / `lookup` (`Validation.swift:137–140`).
  The picker label is "auto (prompt cache on)" (`Views/Model.swift:84`). Two new checks are in
  `ValidationTests.swift`.

## 3. Tests (synthetic only)

### 3.1 New tests

**`tests/auto_resume_check.hpp`** (new). A shared CPU / Metal check,
`auto_resume_matches_fresh(model, P1, tail, stop)`. Slot 0 is resumed; slot 1 is a fresh prefill
of the same full prompt. Every comparison is bitwise: first logits, KV / indexer caches, `pos`,
MTP rows and length, last hidden, then `n_dec` decode steps and the settled end state.

- **Path a, greedy and sampled (seeds 42 / 43).** Prefix of 28 tokens, including 8 decoded tokens
  and 1 parked MTP row; 21-token tail; chunk 8.
- **Path b.** `snapshot_prefix`, then 14 tokens of drafted / verified decode, then rollback with
  `restore_prefix`. Includes:
  - a negative control: rolling back with the scratch bank must differ, and does;
  - regenerate from the kept logits.
- **Interrupt.** A stop observer throws at `R + chunk + 1`; the run resumes from `pos` (40 of 45)
  and matches fresh.
- **Contract.** `R > n`, `R == n` without logits, and a `pos` mismatch each throw.

**`tests/test_orchestrator.cpp:1008`**, "adaptive spec: prefix resume (paths a/b) == fresh
prefill". Runs the shared check on the conditioned model and on the MTP-real model. It also checks:

- the memory contract: GDP slots 4 → 6 with the bank; `prefix_snapshots()` is false without it,
  and `snapshot_prefix` / `restore_prefix` throw;
- the resumed greedy transcript (reuse 23 of 34, 14 new tokens) equals the `RefModel` golden.

**`tests/test_metal_equiv.cpp:1507`**, "metal path: spec auto prefix resume (paths a/b) == fresh".
Same check on Metal at chunk 8, plus the arena invariants.

**`tests/test_serve.cpp:1345–1620`**: four engine-level tests through `Session` / `Generator`:

- **`session_auto`.**
  - Request sequence c → a (reuse 36, 5 parked MTP rows) → b → b → regenerate b. Each result
    equals a cold auto engine, and the greedy text equals a plain engine.
  - A sampled resume equals cold for the same seed; another seed differs.
  - An unrelated prompt takes c.
  - A cancel mid-decode keeps `cached == P1 + gen - 1`; the next request takes path a and equals
    cold.
- **`prefill_cancel_auto`.** Cancelled at 32 of 121 prompt tokens. The prefix and its MTP rows are
  kept; the next request takes path a (reuse 32) and equals cold.
- **`generator_auto_modes`.**
  - plain → auto is cold.
  - auto → plain takes path a, then plain path b via `restore_prefix`; both are bitwise equal to
    cold plain.
  - After a plain start, auto is cold.
  - lookup drops the cache; plain afterwards takes c.
- **`slots_auto`.** Two slots under auto. Slot 0 takes path a after slot 1 ran (its 5 parked rows
  move with the slot); slot 1 takes path b. Both match a one-slot auto engine.

### 3.2 Results (all green)

| command | result |
|---|---|
| `make -f tests/diag.mk nemo` | builds clean (`-Werror`); `build/nemo` was compiled, not run |
| `tests/run_orchestrator.sh all` | opt **22/22 tests, 333 checks, 0 failed**; san (ASan+UBSan) **22/22, 333 checks, 0 failed** |
| `tests/run_metal.sh all` | opt **26/26 tests, 264 checks, 0 failed**; san **26/26, 264 checks, 0 failed** |
| `make -f tests/serve.mk test-serve` (unit, opt) | **30 tests, 1354 checks, 0 failed** |
| ↳ `test_serve.py` (opt) | **24 tests, 365 checks, 0 failed** |
| ↳ unit (san) | **30 tests, 1354 checks, 0 failed** |
| ↳ `test_serve.py` (san) | **24 tests, 365 checks, 0 failed** |
| ↳ fuzz | unit fuzz 6000 cases ok; black-box `nemo_san serve` 857 cases / 20 s ok; leak check 240 cases ok; `exit 0` |
| `swift test --package-path gui` | **127 tests, 1 skipped (pre-existing), 0 failures**; `swift build --product NemoEngine` ok; the app was not launched |

`test-serve` runs `build/nemo serve` (and `nemo_san`) only on the synthetic CPU mini-model it
generates under `build/serve/`. The servers use an ephemeral port (`--port 0`), private
`NEMO_LOCK_FILE` / `NEMO_DEV_LOCK_DIR`, `--arena-warm off` and no `--config`. Nothing touched
`weights/`, port 6366, the live app, its log dir or `.realrun.lockdir`.

## 4. Recommended default

Keep `model.spec` / `--spec` defaulting to **`off`**, as today (`Config.swift:77`, `config.cpp:441`),
until the parent's real-weight A/B (§5) confirms the following on Metal at real chunk sizes:

1. warm == cold greedy;
2. the TTFT win;
3. decode tok/s.

The fix itself is on for `--spec auto` under the existing conditions:

- serve: paths a / b / c;
- chat: path a.

No other CLI or GUI default changed. If the A/B confirms, `auto` becomes the better choice for agent
and multi-turn serve. It no longer pays a full re-prefill per turn and keeps its decode speedup,
for 30.2 MiB per slot.

## 5. Parent real-weight A/B

These runs are for the parent only; none were executed here.

`serve` takes the dev lock `~/nemo-engine/.realrun.lockdir` itself, before its load
(`model.respect_dev_lock`, REPORT-p4 §3). That lock is **non-blocking**: if another real run holds
it, the load fails with `state error` / reason `dev_lock`. So start `serve` only when no
`realrun_lock.sh` job is running, and do **not** wrap `serve` in `realrun_lock.sh`. `chat` / `bench`
do go through `tools/realrun_lock.sh`.

Use a spare port (never 6366) and a private `NEMO_LOCK_FILE`, so the live app's `server.lock` is
not touched.

The path a / b / c rules decide the request design:

- **Path b** needs the new prompt to start with the **whole previous prompt**. Two prompts that
  only share a head take path c; that case is the LCP item in §7.
- **Path a** needs a strict extension of prompt + reply. In chat that is the reasoning splice.

```sh
W=~/nemo-engine/weights; PORT=6399; D=/tmp/ppa-ab; mkdir -p $D
export NEMO_ADMIN_TOKEN=ppa-ab NEMO_LOCK_FILE=$D/server.lock
H="x-nemo-admin: $NEMO_ADMIN_TOKEN"; U=http://127.0.0.1:$PORT
python3 - > $D/prefix.txt <<'EOF'            # ~20K-token shared prefix (adjust the multiplier)
print(open("tools/chat_prompt_prose.txt").read() * 40)
EOF
req() {  # req <name> <json-body>: POST a chat request, keep the reply, print path / reuse / timings
  curl -s $U/v1/chat/completions -d "$2" > $D/$SPEC.$1.json
  python3 - $D/$SPEC.$1.json <<'EOF'
import json, sys, hashlib
r = json.load(open(sys.argv[1])); m = r["choices"][0]["message"]; x = r["x_nemo"]
print(sys.argv[1].split("/")[-1], "path", x["prefix_path"], "cached", r["usage"]["prompt_tokens_details"]["cached_tokens"],
      "/", r["usage"]["prompt_tokens"], "ttft_ms", x["ttft_ms"], "decode_tok_s", x["decode_tok_s"],
      "sha", hashlib.sha256(m.get("content", "").encode()).hexdigest()[:16])
EOF
}
body() {  # body <turn>: turn 1 = [P+Q1]; turn 2 = [P+Q1, reply1, Q2] (spliced onto turn 1's ids)
  python3 - $D "$SPEC" "$1" <<'EOF'
import json, sys
d, spec, t = sys.argv[1], sys.argv[2], int(sys.argv[3])
msgs = [{"role": "user", "content": open(d + "/prefix.txt").read() + "\n\nSummarize this in one line."}]
if t >= 2:
    msgs += [{"role": "assistant", "content": json.load(open(f"{d}/{spec}.r1_cold.json"))["choices"][0]["message"]["content"]},
             {"role": "user", "content": "Now list three key words."}]
print(json.dumps({"messages": msgs, "max_tokens": 512, "temperature": 0, "reasoning_effort": "low"}))
EOF
}
# The splice record (last turn) survives /admin/reset-cache, so r2_cold and r2_warm forward the
# same spliced ids: one from an empty cache, one as a strict extension of the cache.
for SPEC in auto off; do                    # one server per mode, sequentially
  build/nemo serve --weights-dir $W --backend metal --port $PORT --spec $SPEC --temp 0 > $D/$SPEC.log 2>&1 &
  until curl -s $U/health | grep -q '"ready"'; do sleep 2; done   # check $D/$SPEC.log if it never gets ready
  req r1_cold  "$(body 1)"   # c: full prefill
  req r1_regen "$(body 1)"   # b: same prompt -> rollback, cached == prompt, first token from the kept logits
  curl -s -X POST -H "$H" $U/admin/reset-cache >/dev/null
  req r2_cold  "$(body 2)"   # c: turn 2 from an empty cache (reference)
  req r1_again "$(body 1)"   # c: turn 1 again (not a prefix of the cached turn 2), re-records turn 1
  req r2_warm  "$(body 2)"   # a: strict extension of turn 1 + reply 1 -> only Q2 prefilled
  curl -s -X POST -H "$H" $U/admin/shutdown >/dev/null; wait
done
grep -h '"prefix"' $D/*.log | head   # rollback / reset events (or GET /admin/logs?tail=200 while running)
```

Expected for `auto`. Before this branch, every row was `path s`, `cached 0`, with a full prefill.

| request | path | `cached_tokens` | TTFT |
|---|---|---|---|
| `r1_cold` | `c` | 0 | full prefill (several s at 20 K) |
| `r1_regen` | `b` | = `prompt_tokens` | ≈ 0 (no forward) |
| `r2_cold` | `c` | 0 | full prefill |
| `r1_again` | `c` | 0 | full prefill |
| `r2_warm` | `a` | ≈ \|prompt1\| + \|reply1\| | ≈ the prefill of Q2 only (~0.1–0.3 s) |

- `r2_warm` may show `b` (cached = \|prompt1\|, re-prefilling reply 1) instead of `a`. That happens
  when the final step of `r1_again` forwarded drafts past the end of the reply (risk 2). It is
  still correct.
- **Greedy:**
  - `sha(r1_cold) == sha(r1_regen) == sha(r1_again)`;
  - `sha(r2_cold) == sha(r2_warm)` within `auto` (warm == cold);
  - both pairs equal to `off` (REPORT-adaptive-spec showed auto == plain on cold starts). Under
    `off` the paths are the same c / b / c / c / a.
- **`decode_tok_s`:** auto `r2_warm` ≈ auto `r2_cold`. The resume restores the MTP rows instead of
  dropping them, so acceptance must not change. Auto should keep its usual decode gain over `off`.
- **Memory:** `/admin/status` should show +30.2 MiB GDP per slot under `auto` compared with `off`.

```sh
# 2) chat --spec auto multi-turn (path a every turn); compare with --spec off
printf 'Write a haiku about rain.\nNow one about snow.\nAnd one about wind.\n' > /tmp/ppa-turns.txt
tools/realrun_lock.sh build/nemo chat --weights-dir $W --backend metal --spec auto --temp 0 < /tmp/ppa-turns.txt
tools/realrun_lock.sh build/nemo chat --weights-dir $W --backend metal --spec off  --temp 0 < /tmp/ppa-turns.txt
```

Expected: turns 2–3 log `phase prefill reused > 0` (path a), only the new turn's tokens are
prefilled, and the transcripts are identical between auto and off.

**Caveat (Metal rounding).** On Metal with real prefill chunks (≥ `mma_dense_min` 16 rows → MMA
kernels), a resumed prefill splits the prompt at a different row than a cold one. The rows can
round differently, exactly as with plain path a / b today (synthetic Metal is bitwise at chunk 8).
A late greedy divergence between warm and cold, on a near-tie token, is therefore the same class of
difference the plain path already has, not a resume bug. An early divergence, or a different
`cached_tokens` count, is a bug.

## 6. Risks

1. **Arena planning.** The +30.2 MiB per slot is not counted in `server/config.cpp:109`
   (`auto_arena_mb` plans 60 MiB GDP per slot). That is < 0.1 % of the 0.6 × RAM budget, so it was
   not changed.
2. **Overshoot after EOS / max_tokens.** The last auto step of a request can emit ≥ 2 tokens past
   the request's final token (EOS, a stop string, or `max_tokens`). All but the last are forwarded
   and land in `cached` but not in `gen`. The next spliced prompt is then not a strict extension and
   falls back to **path b**, which re-prefills only the previous reply, instead of path a. The result
   is still correct; only the reuse is smaller. Plain decode never forwards past its last emitted
   token.
3. **Chat behaviour change.** `nemo chat --spec auto` now reuses the previous turns (path a),
   whereas before it re-prefilled the whole history. The output should be unchanged (bitwise on
   CPU; see the Metal caveat).
4. **Parked rows** are host memory (< 512 × `dim` floats per slot) and are swapped with the slot.
   An allocation failure while parking drops them, and the next request is then cold (safe).
5. **Thread safety** is unchanged. All of this runs on the engine thread, as the plain path does.

## 7. Open questions

- **EOS cap in `AutoSession::step`.** Truncate accepted drafts at EOS / stop to keep path a after
  every turn (risk 2). This needs care with stop strings, which are text-level.
- **Longest-common-prefix rollback** (lever 5 in the perf synthesis). Path b only rolls back to the
  *previous prompt*. Agents that edit the middle of the context still fall back to c. Fixing that
  needs per-chunk GDP checkpoints, which is a separate item.
- **Telemetry for cancelled prefill.** The `cancelled_prefill` event reports `cached`, not the MTP
  row count. Is that enough for the parent's dashboards?

## 8. Premises checked

- **"Reuse = skip the reset and truncate KV to R": incomplete.** The MTP head must also resume
  (row `R-1` needs `h_{R-1}` and `prompt[R]`). Its deferred rows live in the per-request session
  and die with it in serve, hence the parking in `Engine::cached_mtp`.
- **"GDP can be restored from the existing snapshot": refuted for auto.** The scratch bank is
  overwritten by every verify; the negative control in `auto_resume_check.hpp` shows the restored
  state differs. Hence the dedicated bank.
- **"63 MB extra per slot": refuted.** 63.3 MB is the existing 2-bank total. The extra bank is one
  stride: 30.2 MiB per slot.
- **`core.cpp:514` / `session.cpp:315-321`: confirmed** as the two server touch points (now `:517`
  and `:326`). The cancel path needed one branch.
- **"Fresh-prefill bitwise equality": holds** on CPU and on Metal at chunk 8. For real chunk sizes
  on Metal, see the caveat in §5.
