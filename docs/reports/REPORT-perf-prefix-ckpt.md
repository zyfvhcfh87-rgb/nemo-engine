# REPORT-perf-prefix-ckpt: common-prefix rollback with message-boundary GDP checkpoints

Branch `perf-prefix-ckpt` (base `main` 09ed57e). Workstream item 2 of the performance audit
(`nemo-perf/SYNTHESIS.md`, `server/REPORT.md` §3.2–3.3, `prefill/REPORT.md` §2.e, `cc-crosscheck` P1-1).
Everything was built and tested on synthetic mini-models. No real weights were loaded and no real-weight
binary was run. The real-weight A/B is in §6, for the parent to run under `tools/realrun_lock.sh`.

**Result.** A new serve option, `--prefix-checkpoints N` / `model.advanced.prefix_checkpoints` (0–64,
**default 0 = off**). It keeps up to N copies per slot of the slot's GDP recurrent state, taken at
earlier positions. When a prompt shares only part of the cached one, the engine rolls back to the deepest
checkpoint inside the common prefix (new `prefix_path` `k`) instead of resetting to 0. With N = 0,
every code path, buffer and log line is unchanged.

On the live log this targets the "reset at large `common`" bucket of server REPORT §3.2: **563.8 s**,
plus 97.2 s on the cancelled req33. It does not touch side-request eviction (515 s), spec-auto
(path `s`) re-prefills, or partial path-`b` rollbacks (§7).

## 1. How it works

* **Cache invariant.** KV and indexer rows can be truncated in O(1). GDP state cannot. A checkpoint
  is a copy of the slot's GDP state at position P, plus `last_hidden` and the MTP row count. No KV is
  copied: rows `[0, P)` stay in place. So a checkpoint stays valid exactly as long as the slot is
  never truncated below P. `truncate(slot, len)` drops the slot's checkpoints with P > len. That
  covers `reset`, path `b`, `rollback_verify` and restores, because they all go through `truncate`.
  `mtp_truncate` lowers each record's MTP row count.
* **Storage.** The checkpoints live in extra slots of the existing `GdpStateStore`. The layout is
  `[0,n)` live, `[n,2n)` verify scratch, then `n × N` checkpoint slots. They sit in the same
  registered Metal region, so a save or restore is one GPU `vec_copy16` kernel (`Backend::copy`)
  followed by a sync. On CPU it is a memcpy. The verify scratch (`snapshot_gdp` / `restore_gdp`,
  path `b`, MTP verify) never overlaps a checkpoint slot.
* **Bounded, LRU.** N records per slot. A save with no free record evicts the least recently used one
  (save, restore and touch all count as use). A save at a position that already has a valid record is
  only a refresh, with no copy: the same tokens give the same state.
* **Where checkpoints are taken.** Only during prefill, exactly at forward boundaries
  (`NemoModel::prefill_split`). `plan_checkpoint_prefill` places them:
  * **Server hints** (`checkpoint_hints`, computed from the final prompt ids, spliced or not):
    * the end of the system/tools/settings head, i.e. the first `[INST]`;
    * the starts of the last two messages (after `[/INST]`, `[/TOOL_RESULTS]`, `</s>`, or at an
      opener).

    Each hint adds a forward split, so the checkpoint lands exactly on the boundary.
  * **The tail checkpoint.** One save at the last existing forward boundary that is ≤ `end − 8`.
    It needs no split and no extra forward. This covers the live log's `common = previous prompt − 2`
    case (req5 → req6).
  * **Split legality.** On Metal with the tensor-unit projections (`mma_dense_min` = 16), a forward
    of fewer than 16 tokens runs a different kernel. The planner therefore:
    1. snaps a split that would leave a short piece down to the chunk grid;
    2. drops the last split if the final piece would change route class compared with the unsplit
       prefill.

    The result is that, for the same reuse point, a prefill with checkpoints is **bitwise** the same
    as a prefill without them. On the CPU any split is legal.
* **Reuse decision** (`Generator::start`, plain branch). Paths `a`, `b` and `c` are unchanged.
  Path `k` is added before the reset:
  * The candidate is the deepest valid checkpoint ≤ min(common, prompt − 1, pos, cached).
  * Path `b` still wins when its snapshot is at least as deep.
  * Otherwise path `k`: log `prefix {action: "rollback_checkpoint", common, to}`, restore the
    checkpoint, prefill the rest.
  * If no checkpoint qualifies, the reset runs exactly as before.
  * Hinted checkpoints at or before the reuse point are touched, so the shared system/tools head
    stays the most recently used record.
* **Gating.** Checkpoints are allocated only when all of these hold:
  * `cmd == serve` (the flag is a usage error elsewhere);
  * plain decoding (`--spec off`). Otherwise there is a warning and the capacity is 0;
  * `E.prefix_rollback`.

## 2. Changes

| File:line | Change |
|---|---|
| `src/core/model.hpp:58-62, 284-287` | Cache-invariant and GDP slot layout doc. `EngineConfig::prefix_checkpoints` (0–64, default 0, memory note) |
| `src/core/model.hpp:290-308` | `CkptPrefillPlan` + `plan_checkpoint_prefill(r0, end, chunk, min_piece, hints, tail_min)` (contract incl. the last-piece rule) |
| `src/core/model.hpp:515-553` | Public API: `prefix_checkpoint_{capacity,bytes,save,find,pos,restore,touch,positions,stats}`, `prefill_split`, `split_min_piece` |
| `src/core/model.hpp:686-704` | Private `PrefixCkpt` records, LRU sequence, stats, `ckpt_gdp_slot`, `ckpt_invalidate_above` |
| `src/core/model.cpp:758-759, 884-889` | Validation. GDP store sized `2n + n·N`. Record table |
| `src/core/model.cpp:1966` | `truncate` invalidates checkpoints above the new length |
| `src/core/model.cpp:1970` | Comment fix: one real GDP slot is 31.65 MB, not 63 MB |
| `src/core/model.cpp:2025-2157` | Save (GPU copy + sync, refresh, LRU eviction), find, pos, touch, positions, restore (truncate, copy back, last_hidden, MTP rows, verify-capture invalidation) |
| `src/core/model.cpp:2159-2204` | `prefill_split`: the plan is validated before any forward; segments are chunked from their own start; saves after the matching forward |
| `src/core/model.cpp:2206-2256` | `plan_checkpoint_prefill` (hint snap, last-piece fix-up, tail save) |
| `src/core/model.cpp:2262-2271` | `mtp_truncate` lowers each record's MTP row count |
| `src/app/engine_host.hpp:120-124, 190, 332-351, 383` | `Opts::prefix_checkpoints`, `Stats::ckpt_reused`, `kPrefixCkptTailMin = 8`, `Generator::set_checkpoint_hints`, path letter `k` |
| `src/app/engine_host.cpp:108, 167-169` | `--prefix-checkpoints` parse. Validation 0..64, serve only |
| `src/app/engine_host.cpp:411-423, 506` | `prefix_ckpt_json`. `summary.prefix_checkpoints` (only when enabled) |
| `src/app/engine_host.cpp:627, 774-800` | Allocation only for plain decoding. `init.prefix_checkpoints` {per_slot, slots, bytes, bytes_each}. Warning when requested but disabled |
| `src/app/engine_host.cpp:987-1107` | `Generator::start`: hints (one use), path `k`, planned `prefill_split`, `prefix_ckpt` info event per prefill |
| `src/main.cpp:145` | Help text |
| `src/server/session.hpp:46-50, 87`, `session.cpp:56-86, 126-131, 349` | `checkpoint_hints()`; `PromptBuild::ckpt_hints` / `JobSpec::ckpt_hints`; `Session::run` passes them on |
| `src/server/serve.cpp:466, 539, 667` | Chat / messages: the builder's hints. Completions: hints from the raw ids. JSON/API unchanged except `prefix_path` may be `k` |
| `src/server/config.cpp:328-329, 474` | `model.advanced.prefix_checkpoints` (0–64, reload tier) + `config_json` |
| `docs/serve-api.md` | `prefix_path` `k`; the key row (memory cost); a section on behaviour, memory and log events |
| `tools/prefix_ckpt_ab.py` | Stdlib replay for the parent's A/B (§6). Exercised by `tests/test_serve.py` on the synthetic server |
| `tests/test_orchestrator.cpp:1573-1840` | `test_prefix_checkpoints` (CPU mini-model) |
| `tests/test_metal_equiv.cpp:2394-2540` | `test_prefix_ckpt` (Metal mini-model, serve config + TB config) |
| `tests/test_serve.cpp:1002, 3552-3740` | `init_engine(…, prefix_checkpoints)`; `prefix_ckpt_session`, `prefix_ckpt_long`, `prefix_ckpt_config` |
| `tests/test_serve.py:1587+` | `t_prefix_ckpt` (two synthetic servers, N = 0 vs 3, replay script, log/summary/config checks) |

The GUI is not changed (§7). `auto_arena_mb` is not changed: the load-time clamp already counts
the checkpoint slots through `GdpStateStore::reserved_bytes()`. The root `Makefile` is untouched.

## 3. Tests (synthetic only)

New assertions:

* **CPU** (`test_prefix_checkpoints`):
  * `prefill_split` == `prefill`, bitwise, for logits, KV, indexer, GDP and last hidden, with
    splits in the middle of a chunk.
  * Restore + tail == a fresh prefill of the same ids, bitwise, plus 4 decode steps. A
    truncate-only "restore" with no GDP copy is detectably different.
  * `common = |A| − 2`: the tail checkpoint at 56 + a 17-token re-prefill is bitwise.
  * LRU with touch, refresh with no copy, invalidation by `truncate` / `reset` / restore, per-slot
    isolation.
  * MTP row count: kept, lowered by `mtp_truncate`, min() on restore.
  * The verify scratch survives checkpoint traffic, and a checkpoint survives
    `snapshot_gdp` + `forward_verify` + `rollback_verify` + decode.
  * 11 planner cases, including the Metal last-piece rule. A bad plan throws before any forward.
* **Metal** (`test_prefix_ckpt`, int8 + wide dense with tensor units, chunk 32):
  * The split prefill at 50/75 == prefill, bitwise.
  * Restore at 75 after 4 decoded tokens + a 53-token tail + 4 decode == a fresh 128-token
    prefill, bitwise.
  * Hints 50/90 planned == prefill, bitwise.
  * The unplanned splits (5-token piece; 14-token last piece) are **not** bitwise on tensor units.
    That is why the planner rule exists.
  * TB config (chunk 8): the `|A| − 2` case is bitwise. GPU copy isolation between checkpoints and
    the verify scratch holds. Mean GPU copy times for a 944 KB synthetic slot: save 0.13 ms,
    restore 0.11 ms.
* **Session** (`prefix_ckpt_session`): engine E (N = 3) vs engine R (off) on 6 requests:
  * Paths: E `c k k k b c`, R `c c c c b c`.
  * The kept prefill logits are bitwise equal and the greedy transcripts are equal.
  * 3 restores, 152 tokens not re-prefilled.
  * Hints from `build_chat_prompt` on the synthetic template: `{25, 28, 36}` (first `[INST]`,
    assistant start, last `[INST]`). They are prefix-stable into the next turn.
* **Scaled long head** (`prefix_ckpt_long`, the live 19.8K head at 1/20 scale): a 992-token shared
  head gives path `k` with cached 992 and bitwise logits. Prefill is 74.5 ms against 1,431 ms cold on
  the synthetic CPU model at -O2. A 1984-token head: 95.7 ms against 3,559 ms.
* **Config** (`prefix_ckpt_config`):
  * Default 0. The GUI default document still applies cleanly.
  * Round trip through `config_json`, reload tier.
  * Errors for 65 / −1 / "4" / 1.5 / true.
  * CLI `--prefix-checkpoints` 65 / −1 are usage errors. Another command with it is a usage error.
  * A `--spec lookup` engine allocates no checkpoint slots.
* **HTTP** (`t_prefix_ckpt`): two `nemo serve` processes on the synthetic model, N = 0 and N = 3, run
  through `tools/prefix_ckpt_ab.py`:
  * Paths: `c c c c` vs `c k k k` (tail2 cached 349/373, head 301/367, mid 301/364).
  * Identical greedy ids.
  * Logs: 3 `rollback_checkpoint` events, a `prefix_ckpt` event per prefill, `init` and `summary`
    objects.

Full runs (this worktree, after the last code change):

| Command | Result |
|---|---|
| `make -f tests/diag.mk nemo` | builds clean (`-Werror`). Compile only, never executed |
| `tests/run_orchestrator.sh all` | opt **22/22 tests, 383 checks, 0 failed**; ASan+UBSan **22/22, 383, 0** (baseline before this branch: 21/21, 324) |
| `tests/run_metal.sh all` | opt **26/26 tests, 274 checks, 0 failed**; ASan+UBSan **26/26, 274, 0** |
| `make -f tests/kvsam.mk test-kvsam` / `test-kvsam-san` | **19/19 tests, 18,628 checks, 0 failed** (both) |
| `make -f tests/serve.mk test-serve` | unit opt **29 tests, 1,331 checks, 0 failed**; `test_serve.py` opt **25 tests, 376 checks, 0 failed**; unit san **29 / 1,331 / 0**; `test_serve.py` san **25 / 376 / 0**; unit fuzz 1 / 4 / 0; black-box fuzz (san, 844 cases) ok; leak check (239 cases) ok |

Under ASan the long-head unit test takes 15.7 s (226 ms with checkpoints vs 5,243 ms cold).

## 4. Memory cost

One checkpoint is one GDP slot. On the real model that is 32 GDP layers × 989,184 B =
**31,653,888 B = 31.65 MB**. The live log's `gdp_bytes = 63,307,776` is the two existing slots
(live + verify scratch) for `slots = 1`. Host side, each record also holds a `last_hidden` vector
(dim floats, ~12 KB), which is negligible. No KV or indexer memory is copied.

| N | per slot | `slots = 2` |
|--:|--:|--:|
| 1 | 31.7 MB | 63.3 MB |
| 2 | 63.3 MB | 126.6 MB |
| **4** | **126.6 MB** | 253.2 MB |
| 8 | 253.2 MB | 506.4 MB |
| 64 | 2.03 GB | 4.05 GB |

The store is one anonymous mapping that is registered with the backend. With `resident_at_load` (the
serve default) the residency pass makes it resident at load, so N × slots × 31.65 MB should be counted
as committed from load time. The load-time arena clamp (`clamp_arena_budget`, planned bytes = KV +
indexer + GDP `reserved_bytes`) subtracts it. The server's `arena_mb: "auto"` estimate (60 MB per
slot for GDP) does not include it. At N = 4 that is 0.5 % of a 24 GiB arena.

Per request, the cost is:
* ≤ 1 GDP copy per new checkpoint (head, the last two message starts, tail), each ~0.1–0.2 ms of GPU
  copy + sync on 31.65 MB;
* ≤ 3 extra forward boundaries (pieces ≥ 16 tokens). The split overhead on real weights is not
  measured. It is the main A/B item for short path-`a` tails (§6).

## 5. Expected real-weight gains vs server REPORT §3.2

| §3.2 case | request | common | lost (s) | with checkpoints | expected saving |
|:--|:--|--:|--:|:--|--:|
| reset at `common = 770` | req2 | 770 | 5.4 | path `k` only if the head (first `[INST]`) is ≤ 770 or a tail/message checkpoint is below it. Unknown | 0–5.4 s |
| reset at `common = 19,849` | req5 | 19,849 | 136.0 | head checkpoint (≈ 19.84K, first `[INST]`); re-prefill ≈ common − head + the new tail | ≈ 136 s |
| reset at `common = 31,149` (2-token tail) | req6 | 31,149 | 211.2 | tail checkpoint of req5's prefill at ≥ end − 71 (chunk 64, tail_min 8) → re-prefill ≤ 71 + new tokens | ≈ 210.7 s |
| reset at `common = 19,849` | req7 | 19,849 | 114.5 | head checkpoint | ≈ 114.5 s |
| reset at `common = 19,840` | req32 | 19,840 | 96.7 | head checkpoint | ≈ 96.7 s |
| **subtotal (completed)** | | | **563.8** | | **≈ 558–564 s (9.3 min)** |
| cancelled req33 | req33 | 19,840 | 97.2 | head checkpoint | ≈ 97 s |
| side-request eviction | req25→26 | 91,537 | 515.2 | not addressed (KV overwritten; `slots = 2`) | 0 |
| path-`s` re-prefills | req36/37 | 37K | 373.1 | not addressed (checkpoints need `--spec off`; see perf-prefix-auto) | 0 |
| path-`b` partial | req9/req28 | +2,897 | 16.0 | not addressed (common extends into the reply; would need decode-time checkpoints) | 0 |

The head and tail checkpoints only exist if an earlier prefill in the same slot passed those positions
and the slot was not truncated below them since. In the live run that holds. The 19.84K head was
prefilled cold by the first request of each spec-off load, then kept through paths `a` / `b`, and every
`common` above is measured against a cache that contains it. A reload, an `/admin/reset-cache` or an
unrelated prompt clears it, after which the next prefill recreates it.

## 6. Parent verification

**Synthetic** (no weights; what was run here):

```bash
make -f tests/diag.mk nemo            # compile only
tests/run_orchestrator.sh all         # CPU mini-model: test_prefix_checkpoints
tests/run_metal.sh all                # Metal mini-model: test_prefix_ckpt
make -f tests/serve.mk test-serve     # unit (prefix_ckpt_*) + HTTP t_prefix_ckpt + fuzz, opt and san
make -f tests/kvsam.mk test-kvsam test-kvsam-san
# just the new serve units:
make -f tests/serve.mk test-serve-bin && build/test_serve build/serve/pfx prefix_ckpt_session prefix_ckpt_long prefix_ckpt_config
```

**Real weights (E3 of server REPORT §8; parent only, one run at a time).** Use the same build and flags
for both runs; only N differs. The replay sends:
1. a ~20K-token system prompt + U1 (cold);
2. the same prompt minus its last 2 ids + 1 id + those 2 ids (`common = |P1| − 2`);
3. a new task behind the same system prompt;
4. that task cut mid-message.

Use a port other than the live 6366, and add the usual `--ctx` / `--arena-mb` / config for that run.

```bash
# A: off
tools/realrun_lock.sh bash -c '
  build/nemo serve --weights-dir ~/nemo-engine/weights --spec off --prefix-checkpoints 0 --port 6399 \
      --log-file /tmp/pfx_n0.jsonl > /tmp/pfx_n0.out 2>&1 & S=$!
  until curl -s http://127.0.0.1:6399/health | grep -q ready; do sleep 2; done
  python3 -I tools/prefix_ckpt_ab.py --port 6399 --system-words 15000 --max-tokens 16 > /tmp/pfx_n0.ab.jsonl
  kill -TERM $S; wait $S'
# B: N = 4
tools/realrun_lock.sh bash -c '
  build/nemo serve --weights-dir ~/nemo-engine/weights --spec off --prefix-checkpoints 4 --port 6399 \
      --log-file /tmp/pfx_n4.jsonl > /tmp/pfx_n4.out 2>&1 & S=$!
  until curl -s http://127.0.0.1:6399/health | grep -q ready; do sleep 2; done
  python3 -I tools/prefix_ckpt_ab.py --port 6399 --system-words 15000 --max-tokens 16 \
      --compare /tmp/pfx_n0.ab.jsonl > /tmp/pfx_n4.ab.jsonl
  kill -TERM $S; wait $S'
```

Accept when all of the following hold:
1. **Paths.** B shows `c k k k` with `cached_tokens` in [|P1| − 73, |P1| − 2] for step 2, and ≥ the
   head (the first `[INST]`) for steps 3 and 4. A shows `c c c c`.
2. **Prefill time.**
   * `ttft_ms` for B's steps 2–4 is ≲ 1 s, against A's ~100–135 s each (≈ 20K tokens at
     150–200 tok/s).
   * B's step 1 is within noise of A's step 1. This is the split + copy overhead: check `save_ms` in
     B's `prefix_ckpt` events, expected ≤ ~1 ms each.
3. **Greedy ids.**
   * `same_ids: true` on step 1. With the last-piece rule, the cold prefill is bitwise between A
     and B.
   * On steps 2–4 `same_ids` is expected true. A mismatch there is a near-tie flip from re-chunking
     the tail after the restore point, the same known Metal caveat as paths `a`/`b` (§7.1). Confirm
     any mismatch with `--logits-dump` / `tools/logits_cmp.py` before calling it a bug.
4. **Memory.** `init.prefix_checkpoints.bytes` = 126.6 MB. The summary's peak footprint is
   ≤ A + ~130 MB, with no swap growth.
5. **Regression check on short path-`a` turns.** A 3–4-turn spliced conversation (as `t_reuse`) under
   A and B gives the same `prefill_ms` within noise. This measures the cost of the hint splits on
   35-token tails.

Optional: replay the live 37-request trace (`tools/live_diag.sh` / the live client) under B. The reset
events of §3.2 should become `rollback_checkpoint` with `to` ≈ 19.84K and ≈ 31.1K.

## 7. Risks, refuted premises, open questions

### 7.1 Risks

1. **GDP correctness and state precision.** A restore is a bit copy of the fp32 GDP slot, conv window
   included (the whole `slot_stride`), plus `last_hidden`. There is no recomputation and no precision
   loss. The test that skips the GDP copy shows the check can see a broken restore.
2. **Bitwise equality with a full prefill.**
   * CPU: bitwise for any split (tested).
   * Metal: a checkpointed prefill is bitwise equal to the same prefill without checkpoints. This
     depends on the planner's route rule (tested; unplanned splits are shown not to be bitwise).
   * Restore + tail vs a *cold* prefill is bitwise when every token takes the same kernel route
     (tested with all pieces ≥ 16). The tail after the restore point is chunked from that point, so
     a short final remainder can take the TB kernels where the cold prefill used tensor units, or the
     other way round. That is the same caveat paths `a` and `b` already have, and the same
     flip-envelope acceptance applies. A possible follow-up is chunking the post-restore tail on the
     absolute grid.
3. **MTP rows.** Records keep `mtp_len`. `mtp_truncate` lowers it, and a restore cuts rows to
   min(current, saved). Checkpoints are only allocated for plain decoding, so in serve nothing
   appends MTP rows today. The bookkeeping is there for a later spec-mode extension.
4. **Spec verify scratch isolation.** Checkpoints use their own store slots. A restore drops a pending
   verify capture of the same slot. Both directions are tested on CPU and Metal.
5. **Merge conflicts.** perf-prefix-auto and perf-prefix-persist edit the same `Generator::start`
   region. Everything here sits inside `ckpt_on` blocks and the new path `k` branch. arena-automax
   rewrites `auto_arena_mb`, which this branch does not touch.
6. **Hint heuristics.** Hints are structural (special tokens), not semantic. A template without
   `[INST]` gives no head hint, and only the tail checkpoint applies.

### 7.2 Refuted or adjusted premises

1. **"`snapshot_gdp` copies a ~63 MB slot" / "GDP snapshots are ~63 MB each"** (server REPORT §3.3,
   and the old `model.cpp` comment). One slot is **31.65 MB**. 63.3 MB is the live slot + the verify
   scratch. The checkpoint budget is half of what §3.3 assumed: N = 4–8 costs 127–253 MB per slot,
   not 0.25–0.5 GB.
2. **"Going back to an older prefix needs KV copies (~0.55 GB / 100K)."** Not needed. The KV rows below
   a checkpoint are never overwritten while it is valid, because truncation invalidates it. A restore
   is a truncate + a GDP copy.
3. **"Head-boundary snapshot with no extra persistent memory" / capturing the last chunk's GDP
   projections** (§3.3 item 2). A second rollback point needs its own GDP copy. The existing scratch
   is taken by path `b` and MTP verify. Capturing projections would keep a full chunk's per-layer GDP
   inputs alive and change the prefill path. The tail checkpoint gets the same result: re-prefill
   ≤ 71 tokens, one 31.65 MB copy, no extra forward.
4. **"Any split of a prefill is bitwise"** (true on CPU) does **not** hold on Metal with tensor units.
   Pieces shorter than `mma_dense_min` change kernels. Hence the planner's min-piece and last-piece
   rules (§1, tested).

### 7.3 Open questions for the parent

* **Default.** Recommended: **keep 0 in this merge**, and set **4** (serve, `--spec off`) as the
  default after the §6 A/B. That costs 126.6 MB per slot and recovers ≈ 560 s on the live trace. N = 2
  (head + tail) already covers every §3.2 reset case. N = 4 leaves room for the two message-start
  checkpoints without evicting the head.
* **GUI.** `Config.swift` and `MemoryEstimator` are not mirrored. A GUI document without the key keeps
  the server default, so changing the default in `serve_defaults` needs no GUI change. The memory
  estimator should add N × slots × 31.65 MB.
* **`arena_mb: "auto"`** could subtract N × slots × 31.65 MB, coordinated with arena-automax.
* **Decode-time checkpoints.** Partial path-`b` losses (req9/req28, 16 s) have `common` in the reply.
  A checkpoint at the end of each turn's decode would cover them.
* **Spec modes.** When perf-prefix-auto lands, checkpoints could extend to `--spec auto` (the records
  already track MTP rows). For now they stay plain-only.
