# Prefix spill / restore across in-serve slot replacement (perf2 `prefix_spill`)

Branch `perf2-prefix-spill` (base `main` 9de2161). **Opt-in, default off**: `model.advanced.prefix_spill` (bool),
`model.advanced.prefix_spill_file` (path), `model.advanced.prefix_spill_min_tokens` (default 1024); CLI
`--prefix-spill on|off`, `--prefix-spill-file F`, `--prefix-spill-min-tokens N` (serve only). With the keys absent the
behaviour is unchanged: no hook is installed, no file is touched, and no event is logged (tested). Every synthetic suite
covering the change passes (§5). No real weights were opened, and no `nemo` process was run on real weights. The
real-weight check is parent-run (§7).

## 1. Problem, and what changes

On `model.slots: 1` (the default), any request that does not continue the cached prompt resets the only KV slot
(`prefix_path` `c`). In the live log, req25 was a 347-token side call (a client's title request). It wiped a
91,537-token cache, so req26 (the main conversation's next turn) re-prefilled 93,564 tokens: **526.6 s** instead of
~11.4 s for its 2,027-token tail. About 515 s were lost to one side call.

With the feature on:

- **Save.** Right before `Generator::start` drops ≥ `prefix_spill_min_tokens` cached ids (path `c` reset, or a
  path `k` rollback below them), it calls `Engine::on_prefix_drop`. The Session writes the slot's whole prefix state
  to a small on-disk bank in the existing `NEMOPX01` file format. The state is: ids, KV / indexer / GDP rows, the GDP
  rollback snapshot with its logits, and the slot's splice record.
- **Restore.** Before the next request runs, if a bank entry serves its prompt better than the routed slot's own
  cache, the Session does three things:
  1. validates the entry (fail closed);
  2. spills the slot's current cache in turn, when it qualifies;
  3. imports the entry into the slot, setting `E.cached`, `E.snap` and the splice record.

  `Generator::start` then takes the normal path `a` or `b`. The result is bitwise what the uninterrupted
  conversation produces (§5).

## 2. Design

### 2.1 The bank (a deliberate deviation from per-slot files)

There are `Session::kSpillBank = 2` entries, `<prefix_spill_file>.0` and `.1`. The default path is
`~/.cache/nemo-engine/prefix-spill.bin.{0,1}`. Entries are not tied to a slot. Every slot has the same state layout
(the GDP snapshot of slot k lives at bank slot `k + n_slots` for every k), so an entry restores into whichever slot
the request is routed to. The file's `slot` field is ignored (`check_prefix_state(..., any_slot = true)`).

A per-slot spill file would have moved the problem to disk, not solved it: a long side request on slot 0 would
overwrite slot 0's spilled main conversation. With two entries plus the replacement policy below, one long main
conversation survives any number of side requests. A second conversation also fits.

### 2.2 Save: which entry (deterministic, anti-thrash)

`Session::spill_save` (`src/server/session.cpp:909`) runs when the dropped part is at least
`prefix_spill_min_tokens`, i.e. `cached − keep ≥ min`. It picks the target entry in this order:

1. **extends.** An entry whose ids are a prefix of the evicted ids: an older state of the same conversation. It is
   overwritten. If the ids are equal, nothing is written (`skip` `unchanged`). This avoids rewriting 0.5 GB when the
   restored conversation is evicted again unchanged.
2. **empty.** An unused entry.
3. **consumed.** During a restore, the entry being read. The swap works on the same path because the reader holds
   the old inode open: `write_prefix_state` renames a new file over it.
4. **smallest.** The entry with the fewest tokens (oldest first on ties). If that entry holds more than twice the
   evicted tokens, nothing is written (`skip` `keep_larger`), so a long side prompt cannot push out a much longer
   main conversation.

Other cases:
- A cache with image embedding overrides is never spilled (`skip`). Serve prompts carry none today.
- A restore whose entry contains the slot's whole current cache does not spill it (`skip` `covered`).
- **Path `b`** (rollback to the previous prompt's snapshot) is not spilled. The conversation stays in the slot; only
  the last reply is dropped.
- **Splice record.** It is written only when its prompt is a prefix of the spilled ids, so another conversation's
  record is never attached.
- **Write failure** (unwritable directory, disk full, …): `save_failed` (warn) is logged, nothing in the bank
  changes, and the request goes on (tested).
- **Timing.** The write's wall time is subtracted from the prefill time (`drop_us`, `src/app/engine_host.cpp:1233`).
  It counts in `ttft_ms`, not `prefill_ms` or `prefill_tok_s`.

### 2.3 Restore: when, and what is checked

`Session::spill_restore` (`src/server/session.cpp:993`) runs in `Session::run`, after routing, before
`Generator::start`. It is skipped when the feature is off, `spec != off`, or there is no model.

- **Candidate reuse.** For each entry: path a (the entry's ids are a proper prefix of the prompt, so reuse = |ids|)
  or path b (its rollback snapshot is a prefix of the prompt, so reuse = snap_len). The longest wins, the newest on
  ties.
- **Comparison.** `Session::active_reuse` (`:877`) mirrors what `Generator::start` would reuse from the routed slot
  via a / b / k. The entry is restored only when it reuses strictly more ("don't import when the current cache is
  better").
- **Validation** (`app::check_prefix_state`, split out of `load_prefix_state` with unchanged checks and order):
  - header, meta and state FNV hashes;
  - the config descriptor: weights manifest hash, `params.json` hash, ctx (capacity), dense / lm-head mode, chunk,
    backend, build id, spec;
  - vocab / dim, the context fit, token-id range, and the region layout;
  - and the file's ids / snapshot length equal the in-memory entry (`file content changed`).

  On any failure: `reject` (warn, stage `check` or `import`), the file and entry are deleted, and the request runs on
  the slot's own cache.
- **Install.** `app::import_prefix_state` writes the regions into the slot. The state hash is verified in the same
  pass; on mismatch the slot is reset and the request runs cold. The Session then installs `E.cached`, `E.snap` (ids
  + logits) and the splice record (`recs_[slot]`, `mru_ = slot`), and clears `E.cached_emb` / `E.cached_mtp`.
  `import_slot_state` resets the slot first, which invalidates its prefix checkpoints. A restored entry carries no
  checkpoints.
- **Retention.** Entries stay in the bank after a restore, since a conversation can come back more than once. The
  `restore` event's `kept` is false when the swap overwrote the consumed entry.

### 2.4 Splice records

On one slot, a side request records its own turn and replaces the main conversation's record. The next main turn
then loses the reasoning splice and is encoded verbatim. That is a *different prompt* from what the model produced:
in the synthetic replay, 363 vs 366 tokens.

With the feature on, every valid entry's record is offered to prompt building after the slots' own
(`Session::records()`, `:213`, deduplicated). A continuation of a spilled conversation is therefore still spliced,
as it is with `--slots 2`. `clear_record()` (policy changes) clears these records too.

### 2.5 Lifetime and privacy

| event | bank files |
|---|---|
| load (`Core::do_load`) | `spill_load`. With `prefix_persist` off, or `spec != off`: leftovers and temp files are deleted. With `prefix_persist` on: both entries are re-validated (`reject` stage `load`, deleted when bad) and become the bank, ordered by creation time |
| `POST /admin/reset-cache` (loaded) | deleted (`remove` trigger `admin`) |
| `POST /admin/reset-cache` (unloaded / error) | deleted together with the `prefix_persist` files; **200** instead of 409 when spill is on |
| unload (idle / manual / reload) | deleted (`remove`), unless `prefix_persist` is on **and** the next load's config still reads the same bank (`next_`: spill on, persist on, same path). Then they are kept (`keep`) |
| clean exit (SIGTERM / `/admin/shutdown`) | the same as unload, with trigger `exit` |
| `spec` ≠ `off` | disabled at load (`load` `enabled: false`, warn) and stale files deleted |

- **Privacy.** The files are plaintext token ids (the prompt text is recoverable with the tokenizer) plus the splice
  record (messages, reasoning). Mode 0600, parent directories 0700, atomic temp + fsync + rename (`write_prefix_state`).
- **Exposure window.** Unlike `prefix_persist`, the bank exists while the model is loaded. Turning the feature on
  is the user's choice, it is documented in `docs/serve-api.md`, and reset-cache deletes the bank.

### 2.6 Interplay

- **Paths a / b.** Unchanged. A restore only sets up the state the slot would have had without the side request.
- **Path k (prefix checkpoints).** A rollback to a checkpoint below a long cache spills the full cache first
  (trigger `checkpoint`, `keep` = checkpoint position). A later return restores it when that beats the slot's own a /
  b / k reuse (tested: restore `reuse 95` vs `prev_reuse 40`).
- **Slots 2.** The restore lands in the routed slot, so cross-slot restores happen. The swap reuses the consumed
  entry (tested).
- **`prefix_persist`.** Independent files (`.slot<k>` vs `.<k>`). With both on, an unload writes the slot files and
  keeps the bank, and the next load restores the slots and then re-validates the bank.
- **spec auto / mtp / lookup.** Disabled with a warning; the old behaviour applies.
- **Cancel during a restored request.** Handled exactly like a normal path-a request (the state is already installed).

## 3. Changes (file:line)

| file | change |
|---|---|
| `src/app/engine_host.hpp:117-123` | `Opts::prefix_spill`, `prefix_spill_file`, `prefix_spill_min_tokens` (default off / "" / 1024) |
| `src/app/engine_host.hpp:318` | `Engine::on_prefix_drop` hook (serve only; null by default) |
| `src/app/engine_host.hpp:428-439` | `check_prefix_state`, `import_prefix_state`, `default_prefix_spill_path`, `prefix_spill_path` |
| `src/app/engine_host.cpp:145-147, 244-248` | flags; validation (min-tokens 1..1048576; serve-only) |
| `src/app/engine_host.cpp:1231-1242, 1319, 1330, 1397, 1408` | `Generator::start`: hook before a path k rollback / path c reset; spill time out of prefill time |
| `src/app/engine_host.cpp:1856-1968` | default path; `load_prefix_state` = `check_prefix_state` + `import_prefix_state` (same checks / order; `any_slot` for the bank) |
| `src/server/session.hpp:208-271, 284-288` | bank API + policy doc; `SpillEntry`, `spill_`, `spill_recs_` (under `rec_mu_`), `spill_seq_` |
| `src/server/session.cpp:213-243` | `records()` offers the bank's records; `clear_record()` clears them; `reset_slots` clears the bank |
| `src/server/session.cpp:381-391` | `Session::run`: restore before `Generator::start`; installs / clears the drop hook (RAII) |
| `src/server/session.cpp:852-1161` | `spill_active`, `spill_info`, `active_reuse`, `spill_drop_entry`, `spill_save`, `spill_restore`, `spill_load`, `spill_remove`, `spill_unload` |
| `src/server/core.cpp:368-386` | unloaded reset-cache also deletes the bank (200 with spill on) |
| `src/server/core.cpp:573-574, 635-646, 830-831, 893-894` | load → `spill_load`; unload → `spill_unload(reason, next_reads)`; reset-cache → `spill_remove("admin")`; exit → `spill_unload("exit")` |
| `src/server/config.cpp:371-383, 537-539` | config keys (bool / string with `~` / int 1..1048576), emitted by `config_json` |
| `src/main.cpp:178-182` | `--help` lines |
| `src/diag/log.hpp:73-83` | `prefix_spill` event schema |
| `gui/Sources/NemoKit/Config.swift`, `EngineArgs.swift`, `docs/design-gui-app.md` §4 | GUI contract: defaults / parse / emit, `commonFlags`, `advancedConfigKeys`, the §4 Advanced paragraph (same order) |
| `docs/serve-api.md` | §9 "Prefix spill" (save / restore / lifetime / disk / privacy / events), reset-cache row, §11 rows |
| `tools/prefix_spill_ab.py` | the parent's HTTP replay (client only; never starts a server or reads weights) |
| tests | `tests/test_serve.cpp` (`SpillRig`, `test_prefix_spill_session`, `test_prefix_spill_core`), `tests/test_serve.py` (`t_prefix_spill`), `tests/test_metal_equiv.cpp` (`test_prefix_spill_metal`) |

## 4. Disk, time, memory

- **Entry size.** The same as a `prefix_persist` slot file: ~5.3 KB per cached token + 63 MB (GDP live + snapshot).
  That is ≈ 0.55 GB for the live 91.5K-token cache, ≈ 1.45 GB at 262K, and ≈ 5.6 GB at 1M.
- **Bank size.** At most **2 entries**: ≤ 1.1 GB at ~100K tokens, ≤ 11 GB at 1M ctx. There is no free-space check:
  a full disk gives `save_failed`, and the request proceeds.
- **Write.** ~0.3–0.6 s per 0.55 GB (the persist measurements). It is paid by the request that evicts: the side
  call's TTFT grows by that much. It does not count as prefill time.
- **Read.** ~0.1–0.3 s per 0.55 GB, plus hashing at ~30 GB/s (~20 ms). It is paid by the returning request.
- **Synthetic.** CPU, 1 MB files: save ~1.0–1.3 ms, restore ~1.5 ms (`tools/prefix_spill_ab.py` log tail). Metal
  mini model: the swap plus imports are bitwise.
- **Memory.** The in-memory index holds the ids of ≤ 2 entries (4 B/token: 0.4 MB per 100K) plus ≤ 2 splice
  records. The import writes into the KV reservation that already exists; nothing new is allocated.
- **SSD writes.** Each eviction of an extended main conversation rewrites its entry. With a side call after every
  main turn at ~90K tokens, that is ~0.55 GB written per turn. `unchanged` skips the case where nothing was added
  since the last spill.

## 5. Tests (synthetic only) — exact results

All tests run on generated mini-models (`tests/orch_synth.hpp`, `build/diag_synth`) under `build/`. None opens
`weights/**`, `~/Downloads/**` or real tokenizer / params files.

- **`build/test_serve … prefix_spill_session`** (82 checks; CPU engine + Session, min_tokens 32, ctx 256):
  - main / side / main: entry 0 saved `empty` (86 tokens, snap 81, record). The side call's file is 0600, no temp
    file is left over, and the spill-off rig has no files.
  - The follow-up restores the entry (`reuse 86`, `prev_reuse 0`, `kept`). It is path a with `cached_tokens` 86 and
    only the tail prefilled. Its greedy transcript equals both the uninterrupted engine and the spill-off cold
    prefill, and the record comes back.
  - `extends` replaces the older entry; regenerate restores via path b from the kept logits (`prefilled` 0).
    `unchanged` skip.
  - Free-entry spill, then restore through the snapshot (path b, `reuse 88`).
  - `smallest` / `keep_larger` policy (96 vs 43 kept; 96 vs 58 replaced).
  - Nothing is logged or written below min_tokens. Records are offered after the slot's own; `clear_record`.
  - Rejections fail closed, deleting the file and entry, and the request runs on the slot cache:
    - a state-block flip (stage `import`: the slot is reset, cold, same transcript);
    - a header flip;
    - truncation (`file size`);
    - a meta flip;
    - a missing file;
    - a ctx-512 descriptor mismatch (`capacity`);
    - `file content changed`.

    After all that, the bank works again.
  - Write failures never fail the request: a parent that is a file (`open tmp: Not a directory`), and a read-only
    directory (no leftovers).
  - `spec lookup`: disabled, the stale file is deleted, and nothing is spilled.
  - Prefix checkpoints: path k spills with trigger `checkpoint` (keep 40, tokens 95), and the later restore is
    `reuse 95` vs `prev_reuse 40` with a bitwise-equal transcript. A small path-k drop (< min) writes nothing.
  - Two slots: a cross-slot restore into the routed LRU slot, and the `consumed` swap (`kept: false`).
- **`build/test_serve … prefix_spill_core`** (74 checks; the full Core with config):
  - Persist off: the bank goes with reset-cache (`remove` admin), unload (`manual`) and exit. Unloaded reset-cache
    with spill on returns 200, "0 files".
  - Persist on: the bank is kept across idle unload / exit, re-validated at load (`entries 1`, `persist true`), and
    the autoloaded continuation is path a with `cached` 64, the same transcript as the reference engine.
  - A pending config that would not read the bank back (persist off / spill off / another file) makes the unload
    delete it.
  - A corrupt kept file: `reject` stage `load`, deleted, and the next request is cold with the same transcript.
  - Feature off: no events, no files.
  - Config keys: defaults, round trip, `~` expansion, type / range errors, reload tier, GUI default doc. CLI flags and
    serve-only validation.
- **`tests/test_metal_equiv` "prefix spill: live-model swap …"** (Metal backend, synthetic metal-shaped model):
  1. A is spilled; B prefills the same slot.
  2. With a reader holding A's file, B is written over the same path, and A is imported from the held reader.
  3. A continues **bitwise** like an uninterrupted model (path a logits + 4 decode steps, and path b on the restored
     snapshot == a fresh full prefill).
  4. B, read back from the file into slot 1, continues bitwise like a model that only ran B.
  5. Slot 0 is untouched by slot 1's import.
- **`tests/test_serve.py t_prefix_spill`** (HTTP, `nemo serve` on the synthetic CPU model):
  - At `--slots 1` with spill on, the follow-up after a side request is path a with the same `cached_tokens` and
    the same greedy reply as without the side request.
  - Files are 0600 in a 0700 directory. Events go load → save(reset) → save(restore) → restore.
  - reset-cache deletes the files, and a clean exit leaves the directory empty.
  - `tools/prefix_spill_ab.py` replay, three servers:
    - off + side calls: main paths c c c;
    - reference `--no-side`: c a a;
    - on + side calls: c a a, with `cached_tokens` equal to the reference, `same_prompt` and `same_ids` on every
      main step, and `--expect-spill` passing: `main1 c 0/308, side1 c 0/126, main2 a 313/366, side2 c 0/96,
      main3 a 371/412`.
- **GUI** `cd gui && swift test`: **130 tests, 0 failures** (1 skipped: `testKeychainRoundTrip`, which needs
  `NEMO_TEST_KEYCHAIN=1` and was already skipped before this change). This includes the contract tests
  `testAcceptedFlagsMatchTheServerSources`, `testAdvancedKeysAreTheDesignTable` and `testFlagOnlyKeysMatchTheServer`.

Suite results (this branch, synthetic):

| suite | result |
|---|---|
| `tests/run_serve.sh opt` | unit `test_serve: 42 tests, 1936 checks, 0 failed`; `test_serve.py (opt): 27 tests, 461 checks, 0 failed` (exit 0) |
| `tests/run_serve.sh san` (ASan + UBSan) | unit `test_serve: 42 tests, 1936 checks, 0 failed`; `test_serve.py (san): 27 tests, 461 checks, 0 failed` (exit 0) |
| `tests/run_fuzz.sh all` (= `run_serve.sh fuzz`, ASan + UBSan) | unit fuzz 6000 cases ok; black-box `fuzz_serve (san)`: 797 cases / 20 s ok; leak check `0 leaks for 0 total leaked bytes` (exit 0) |
| `tests/run_metal.sh opt` | `32/32 tests passed, 350 checks, 0 failed` (exit 0) |
| `tests/run_metal.sh san` (ASan + UBSan) | `32/32 tests passed, 350 checks, 0 failed` (exit 0) |
| `tests/run_diag.sh opt` (CLI on synthetic models; covers the `Generator::start` edit) | `14/14 tests passed, 667 checks, 0 failed` (exit 0) |
| `make -f tests/diag.mk nemo -j6` | compile-only, clean (`-Werror`) |
| `cd gui && swift test` | 130 tests, 1 skipped (env-gated keychain), 0 failures |

`tests/run_orchestrator.sh` is not affected: it builds only `src/core` + tokenizer / template, and `src/core` is
unchanged. `run_diag.sh san` was not run; the san coverage of the changed host code comes from `test_serve_san` and
`nemo_san` above.

## 6. Expected real-weight effect (not measured here)

| case (slots 1, spec off) | today | with `prefix_spill on` |
|---|---|---|
| live req25 → req26 (91.5K cache, 347-token side call, 2,027-token tail) | req26 re-prefills 93,564 tokens: **526.6 s** | req25 TTFT + ~0.3–0.6 s (write); req26 ≈ 0.1–0.3 s restore + ~11.4 s tail ≈ **12 s**. **~515 s saved** |
| side call after a 37K conversation | the next turn re-prefills ~185 s | ~0.1–0.2 s write + ~0.1 s read + the tail |
| a side call whose own cache ≥ min_tokens, at the return | — | + one more write (the side cache, ≤ 2 × the main entry by policy) |
| conversation never returns | — | one write per eviction (≤ 2 entries on disk) |

The output is bitwise the uninterrupted conversation's. On Metal, path a / b keep the existing chunking caveat
(docs/serve-api.md §9 prefix checkpoints). Compared with a server that never saw the side request, the split is
identical, so it is bitwise.

## 7. Parent verification (exact; real weights only by the parent)

1. **Synthetic** (no real weights): `tests/run_serve.sh all` (opt + san + fuzz), `tests/run_metal.sh all`,
   `cd gui && swift test`. Expect the counts in §5.
2. **Real weights**, one process at a time under `tools/realrun_lock.sh`, on a port other than the live app's (for
   example 6399), `--spec off --slots 1`, spill file under a scratch dir:
   ```sh
   W=~/nemo-engine/weights; OUT=build/prefix_spill; mkdir -p $OUT; export NEMO_ADMIN_TOKEN=pfx-spill-check
   # (a) feature on: reference first (no side calls), then the side-call replay compared with it
   tools/realrun_lock.sh build/nemo serve --weights-dir $W --backend metal --spec off --slots 1 --port 6399 \
       --prefix-spill on --prefix-spill-file $OUT/bank.bin --log-file $OUT/on.jsonl &
   python3 -I tools/prefix_spill_ab.py --port 6399 --admin-token $NEMO_ADMIN_TOKEN --no-side > $OUT/ref.jsonl
   python3 -I tools/prefix_spill_ab.py --port 6399 --admin-token $NEMO_ADMIN_TOKEN --compare $OUT/ref.jsonl \
       --expect-spill --log-tail > $OUT/on_replay.jsonl; echo "exit $?"
   curl -s -X POST -H "x-nemo-admin: $NEMO_ADMIN_TOKEN" http://127.0.0.1:6399/admin/shutdown
   # (b) feature off: the old cost of the same side calls
   tools/realrun_lock.sh build/nemo serve --weights-dir $W --backend metal --spec off --slots 1 --port 6399 \
       --log-file $OUT/off.jsonl &
   python3 -I tools/prefix_spill_ab.py --port 6399 --admin-token $NEMO_ADMIN_TOKEN > $OUT/off_replay.jsonl
   curl -s -X POST -H "x-nemo-admin: $NEMO_ADMIN_TOKEN" http://127.0.0.1:6399/admin/shutdown
   ls $OUT   # bank.bin.* must be gone after the clean shutdown
   ```
   The default `--system-words 60000` gives an ~80K-token head, so each cold prefill takes ~7–8 min. Use
   `--system-words 15000` (~20K tokens) for a quicker first pass.
3. **Expect:**
   - (a) exits 0. main2 / main3 are path `a` (or `b`) with `cached_tokens` ≥ the previous main prompt, and
     `same_prompt` / `same_ids` are true against `ref.jsonl`.
   - In `prefix_spill` events: `save` (trigger reset, ~0.55 GB at 80K, `ms` ~300–600) before each side call, and
     `restore` (`ms` ~100–300) before main2 / main3.
   - main2 TTFT ≈ restore + tail. In (b), main2 / main3 are path `c` with TTFT ≈ a full prefill.
   - `bank.bin.*` is gone after shutdown.
4. **Decision rule.** Recommend `prefix_spill: true` for single-slot users with agent clients when step 3 holds and
   the restore + write cost is < 5 % of the avoided prefill. Otherwise keep it off and report the failing check.
   Recommended default until then: **off**. The live alternative is `--slots 2` (no disk, more RAM).

## 8. Risks

- **Disk and SSD wear.** Up to 2 entries (≤ 1.1 GB at 100K, ≤ 11 GB at 1M ctx), and one rewrite per eviction of a
  grown conversation. There is no free-space check (`save_failed` on ENOSPC). `prefix_spill_min_tokens` bounds tiny
  writes.
- **Privacy.** Conversation token ids and splice records are on disk while the model is loaded (§2.5). Mitigations:
  opt-in, 0600 / 0700, deletion at reset-cache / unload / exit (unless persist), and FileVault.
- **Latency moved to the side call.** The evicting request pays the write (~0.3–0.6 s at 90K). That is small against
  the minutes saved, but visible on a title call.
- **Stale or foreign state.** It is validated like `prefix_persist`: manifest + params hashes, ctx, numerics knobs,
  backend, build id, spec, plus an exact ids / snap match with the in-memory entry. A dirty-tree rebuild keeps the
  same build id (development only, as for persist). An entry is used only when its ids prefix the prompt, so a stale
  entry is harmless.
- **Two servers sharing a spill file.** Each server's in-memory index and the `file content changed` check make a
  foreign overwrite fail closed (`reject`), but two such servers would keep deleting each other's entries. Use
  distinct files (the GUI runs one server).
- **Policy limits.**
  - Two entries: a third long conversation evicts the smallest, or is skipped by `keep_larger`.
  - `keep_larger` can refuse to spill a medium conversation while a stale huge entry holds the bank, until
    reset-cache or until that entry is superseded (`extends`).
  - A restored entry has no prefix checkpoints.
- **Orphans.** Files kept with `prefix_persist` are left on disk if the process crashes and the next run has spill
  off. A spill-on load with persist off deletes them, as does `reset-cache` with spill on. The same holds for
  `prefix_persist`'s own files.

## 9. Premises checked / deviations from the brief

- **Confirmed.** On slots 1, a non-continuing request resets the only slot (`Generator::start` path c,
  `src/app/engine_host.cpp:1327`). The side call's prefill is tiny; the loss is the next main turn's full re-prefill.
- **Deviation: a 2-entry bank, not `<file>.slot<k>` per slot** (§2.1). Per-slot files would let a long side request
  overwrite the spilled main conversation of the same slot. The bank decouples entries from slots and allows
  cross-slot restore.
- **Found while testing: the splice record.** On one slot without spill, the side call's record replaces the main
  conversation's, so the next main turn is encoded verbatim. That is a different prompt (363 vs 366 tokens in the
  synthetic replay) and also changes the reply. With spill on, the spilled record keeps the splice. Consequence for
  verification: a spill-off run *with* side calls is not a bitwise reference; the uninterrupted conversation
  (`--no-side`) is. The live req26 log line shows `spliced: true`, so that client's side call did not record a turn
  (or recorded one that did not displace the main record). The fix covers both cases.
- **Path b is not spilled.** It keeps the conversation (only the last reply is cut). Spilling there would cost a
  write per regenerate.
- **Unloaded reset-cache is 200 with spill on** (it was 409 unless persist was on), because there are files to
  delete. It is documented, and unchanged with spill off.
- **The spec gate.** Under spec auto / mtp / lookup the feature is rejected with a warning (`load` `enabled: false`),
  not silently ignored. The CLI accepts the flags so the config can be prepared before a spec change.

**Merge note (parent).** `main` moved past this branch's base 9de2161: it now has perf2-prefetch-budget,
pressure-guard, ckpt-auto, budget-exact and reload-drain, at 3c86d11. A read-only `git merge-tree HEAD main`
reports content conflicts in `docs/design-gui-app.md`, `docs/serve-api.md`, `gui/Sources/NemoKit/Config.swift`,
`gui/Sources/NemoKit/EngineArgs.swift`, `src/server/config.cpp`, `tests/test_metal_equiv.cpp`, `tests/test_serve.cpp`
and `tests/test_serve.py`. All of them are append-at-the-same-spot collisions: flag / key lists, the §4 Advanced
paragraph, config fields and emission, test tables. Keep both sides, with the `prefix_spill*` entries after the
other branches' entries, in the same order in `advancedConfigKeys`, the `Config.swift` emission and the §4 paragraph,
then re-run `cd gui && swift test` and the suites in §5. `src/app/engine_host.*`, `src/server/session.*` and
`src/server/core.cpp` auto-merge. After ckpt-auto, path k also runs under `--spec auto`. The spill hook is installed
only when `spill_active()` (spec off), so auto is unaffected.

## 10. HARD GATES (repeated from the brief, observed)

- This Mac has a 64 GB unified pool, and the user forbids loading full model weights in tests or benchmarks. Never
  run `nemo`, `nemo serve`, `nemo bench`, `nemo chat`, `nemo eval`, `nemo vision`, `build/NemoEngine.app`, or anything
  that reads real weights (`~/nemo-engine/weights`, `~/Library/Application Support/NemoEngine`,
  `~/.cache/nemo-engine`, `~/Library/Logs/NemoEngine`) or `.realrun.lockdir`. Never touch port 6366. No real-weight
  or live-model runs. The repo's existing synthetic test suites (tiny generated models, synthetic test servers) are
  allowed; `make -f tests/diag.mk nemo -j6` compile-only is allowed.
  → Only the synthetic suites above ran (`nemo serve` only on `build/serve/**` synthetic models, ephemeral ports,
  scratch locks). No real weights, `~/.cache/nemo-engine`, `.realrun.lockdir` or port 6366 were touched. §7 is
  parent-only.
- Touch only the worktree `/Users/razvan-constantinbotezatu/nemo-engine-perf2-prefix-spill` on branch
  `perf2-prefix-spill`. Do not modify the main checkout, other worktrees, live app dirs, live config, or shared
  scratch outside `~/.hermes/cache/scratch/nemo-perf2/impl/prefix-spill/`.
  → Only this worktree changed (suite logs go to that scratch dir).
- Preserve existing defaults and bitwise / greedy identity unless explicitly asked. New behaviour must be opt-in /
  flag-gated (default off).
  → Default off; with it off, no hook, no file and no event (tested).
- GUI contract updated in the same commit (`EngineArgs.swift` `commonFlags` + `advancedConfigKeys`, `Config.swift`,
  `docs/design-gui-app.md` §4 in exact order); `swift test` passes.
