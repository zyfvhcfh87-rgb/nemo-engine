# REPORT — diag: runnable entry point, structured logging, live diagnostics harness

Branch `diag`. All commits are local and unpushed. The root Makefile is untouched.

**What this enables.** The user runs the real model (`tools/live_diag.sh`) and brings back `logs/<timestamp>/`. That directory has enough to diagnose a broken or stuttering run after the fact:
- the engine's own JSONL event log: init, per-layer, per-kernel and per-token timings, arena, MTP, KV;
- the machine state before, during and after the run;
- `DIAGNOSTIC_SUMMARY.md`, which reduces both to tables.

**Memory constraint.** No weights, safetensors, `weights/*.bin` or real `tekken.json` file was opened, mapped or read. Every run here used two synthetic mini-models in the native layout, written by `build/diag_synth` (it reuses `tests/orch_synth.hpp`) under `build/diag/`:
- CPU dims: 4.8 MB on disk;
- metal-shaped dims: 18 MB.

The harness probes are read-only: `memory_pressure -Q` (it never applies pressure), `sysctl`, `vm_stat`, `ps`, `df`, and `du` (metadata only).

```
tests/run_diag.sh            # opt (full suite) then san (ASan+UBSan, engine-facing subset); exit 0 = all pass
tests/run_diag.sh opt|san
make -f tests/diag.mk nemo   # build/nemo only
```
Parent wiring at merge: `nemo test-diag: ; $(MAKE) -f tests/diag.mk $@`.

**First live run** (after unloading Hermes and the other resident model servers; the pre-flight will name any that are left):
```
tools/live_diag.sh --weights-dir <converted weights dir> --tokens 256 --prompt 512          # bench, metal, debug log
tools/live_diag.sh --weights-dir <dir> --mode chat --chat-prompt "Explain MoE routing."     # one chat turn
tools/live_diag.sh --weights-dir <dir> --mode chat                                          # interactive REPL
# extra engine flags after --, e.g.:  -- --arena-mb 20480 --ctx 16384 --io-threads 8 --mtp off
```
Bring back the whole `logs/<timestamp>/` directory; `DIAGNOSTIC_SUMMARY.md` is the entry point.

## Deliverables

| file | what |
|---|---|
| `src/main.cpp` | The `nemo` CLI: `chat` (REPL) and `bench`, a JSON exit summary on every path, signal handling, the slow-step detector. |
| `src/diag/log.{hpp,cpp}` | `EventLog` (JSONL, monotonic `t`, levels, stderr mirror at warn+), `Json` builder, `proc_mem()` (RSS and physical footprint). **The schema contract is the header comment.** |
| `src/diag/tracer.{hpp,cpp}` | `Tracer` (a `ForwardObserver` that emits `forward` / `layer` events with a phase tag) and `TimedBackend` (a `Backend` decorator that emits one `kernel` event per backend op). |
| `src/core/model.{hpp,cpp}` | **The only engine change:** `LayerKind`, `ForwardObserver`, `EngineConfig::observer`. `ProfScope` also reports to the observer. It is timing-only (§6). |
| `tools/live_diag.sh` | The user-facing harness: pre-flight, a background sampler every 2 s, launch, post-flight, summary. bash 3.2 + BSD awk. |
| `tools/diag_summary.py` | Builds `DIAGNOSTIC_SUMMARY.md` from a run directory (python stdlib). It also works on a bare `events.jsonl`. |
| `tests/diag.mk`, `tests/run_diag.sh`, `tests/test_diag.py`, `tests/diag_synth.cpp` | Sub-Makefile, entry point, 11 tests / 484 checks (opt) + 6 / 172 (san). |

---

## 1. Log schema (`nemo-diag-v1`)

Format: one JSON object per line. Every line has three fields:
- `t`: integer µs since the log opened. It is steady-clock and stamped under the write lock, so it is **non-decreasing in file order**.
- `ev`: the event type.
- `lvl`: the level.

Alignment and order:
- **Wall time.** The first line is always `log_open`. Its `wall_epoch_us` is the wall time at `t = 0`, so `wall = wall_epoch_us + t`. The summary uses this to align steps with `samples.jsonl`.
- **Last line.** The last line of any run that did not crash is `summary`. A crash ends the log with `error` "fatal signal N".

Levels: `error < warn < info < debug < trace`. The default is `info`; the harness uses `debug`. `warn` and `error` are always counted and mirrored to stderr as `nemo: warn: <msg> <ctx json>`.

**Buffering.** Lines are kept in memory and written at step boundaries: after every `token` event, at the end of a prefill, and whenever 4 MB are pending inside a long prefill. So **no disk write happens inside a timed layer or kernel**, and a stall on the log's disk is never charged to a layer. `warn` and `error` are written and flushed immediately. A crash loses at most the events of the step in progress.

| ev | lvl | when | fields |
|---|---|---|---|
| `log_open` | info | first line | `schema`, `wall_epoch_us`, `pid`, `argv[]`, `build` (git short sha), `level` |
| `init` | info | model loaded | `backend`, `weights_dir`; `mmap{dense_bytes, experts_bytes, dense_mapped, experts_mapped, dense_resident_frac, experts_resident_frac}` (mincore: no page faulted); `arena{budget_bytes, capacity_bytes, slots, slot_bytes, expert_span_bytes, io_threads, prefetch, reader_nocache}`; `kv{capacity_tokens, kv_reserved_bytes, indexer_reserved_bytes, budget_bytes, kv_bytes_per_token, indexer_bytes_per_token, dsa_layers}`; `gdp_bytes`; `schedule{sublayers, blocks, gdp, dsa, moe, dense_ffn, indexer, pattern, notes}`; `mtp{present, depth, enabled}`; `params{..}`; `sampler{..}`; `prefill_chunk`, `kernel_events`, `tokenizer`, `hw_memsize`, `rss`, `footprint`, `init_us` |
| `phase` | info | end of a prefill / the decode loop / a chat turn | `name` (`prefill` \| `decode` \| `turn`), `tokens`, `us`, `tok_s`. Prefill adds `reused`, `first_token`, `kv_bytes`, and cumulative `arena{..}`; turn adds `turn`, `prompt_tokens`, `generated`, `eos` |
| `forward` | debug | each model forward | `fwd` (counter), `phase`, `slot`, `p0`, `n`, `us` |
| `layer` | debug | each mixer / FFN / readout / MTP call | `fwd`, `phase`, `blk`, `id` (manifest layer id; -1 for readout/mtp), `kind` (`gdp` \| `dsa` \| `moe` \| `dense` \| `readout` \| `mtp`), `n`, `us` |
| `kernel` | debug | each backend op (`--kernel-events`, auto = on for metal) | `fwd`, `phase`, `id` and `kind` (the enclosing layer), `name` (`matmul_{bf16,f32,fp8}`, `gdp_mixer`, `dsa_kv_append`, `dsa_indexer_k_append`, `dsa_indexer_topk`, `dsa_sparse_mqa`, `experts`), `n` (tokens; for experts, the calls in the batch), `us`; matmul adds `r`, `c` |
| `token` | info | each decode step (1 token, or 1..4 with MTP) | `step`, `phase`, `pos`, `emitted`, `ids[]`, `us`, `us_per_tok`, `fwd0`, `fwd1`; `arena{hits, misses, pf_issued, pf_hits, evict, read_bytes}` (**deltas for this step**) plus `used_bytes` (absolute); `hits_total`, `misses_total`, `mtp{drafted, accepted, rejected}` (deltas); `kv_bytes` (KV + indexer + MTP KV in use), `gdp_bytes`, `rss`, `footprint` |
| `stats` | info | chat `/stats` | the same object as `summary` |
| `bench` | info | bench start | `prompt_tokens`, `tokens`, `id_lo` |
| `prefix` | info | chat: the cached tokens are not a prefix of the new prompt | `cached`, `common`, `action: "reset"` |
| `reset` | info | chat `/reset` | (no fields) |
| `residency` | info | exit | `dense_resident_frac_{start,end}`, `experts_resident_frac_{start,end}` |
| `warn` | warn | anywhere | `msg`, `ctx{..}`. Engine warnings: planned resident set > 85% of RAM, arena < 2 layers of experts, `--ctx` < prompt + tokens, schedule notes, `slow step`, interrupted, empty assistant reply, tokenizer/model vocab mismatch. **`slow step`** fires when the raw step `us` exceeds `--stall-factor` × the running median of the last 32 steps; its ctx carries `step, us, median_us, factor, emitted, fwd0, fwd1`. The first 20 are logged, then one "suppressed" line. |
| `error` | error | exception or fatal signal | `msg`, `ctx{phase, step, generated, pos, capacity, fwd, layer, layer_kind}`. `layer` / `layer_kind` are the last layer **begun** in the failing forward, so an exception inside a layer names it (test: `@moe:21`). A signal gives `ctx{phase, signal}`. |
| `summary` | info | exit (also stdout's last line and `--summary-file`) | `status` (`ok` \| `error` \| `usage_error` \| `interrupted`), `cmd`, `exit_code`, `error`, `backend`, `prompt_tokens`, `prefilled_tokens`, `reused_tokens`, `generated_tokens`, `steps`, `turns`, `prefill_ms`, `prefill_tok_s`, `ttft_ms`, `decode_ms`, `decode_tok_s`, `ms_per_step{p50, p95, p99, max}` (raw step time), `ms_per_token{..}` (step / emitted), `slow_steps`, `arena{hits, misses, hit_rate, prefetch_*, evictions, bytes_read, io_errors, exhausted}`, `mtp{enabled, steps, drafted, accepted, rejected, acceptance, tokens_per_step, acceptance_at_depth[3]}`, `peak{kv_bytes, gdp_bytes, arena_used_bytes, rss, footprint}`, `warnings`, `errors`, `wall_ms` |

**Phases** tag every `forward`, `layer` and `kernel` event with what the engine was doing:
- `prefill`;
- `decode` (plain step);
- with MTP, the decoder's three sub-calls: `draft`, `verify`, and `commit` (the GDP re-forward after a partial accept).

**Accounting identities.** The tests check these:
- prefill `arena.hits` + Σ token `arena.hits` = summary `arena.hits` (the same holds for misses);
- Σ token `emitted` + 1 = `generated_tokens`, because the first token comes from the prefill logits;
- Σ token `mtp.drafted` and `mtp.accepted` = the summary's values;
- `peak.kv_bytes` = max over token `kv_bytes`;
- token `kv_bytes` never decreases.

**Exit protocol.** On every path, the last line of stdout is the summary JSON.

| path | exit code | stdout | log |
|---|---|---|---|
| ok | 0 | summary | ends with `summary` |
| runtime error | 1 | summary, `status: error` | `error` event with context, then `summary` |
| usage error | 2 | summary, `status: usage_error` | written if `--log-file` was parsed |
| SIGINT / SIGTERM / SIGHUP | 130 | summary, `status: interrupted` | decode: the current step finishes. **Prefill is interrupted at the next forward boundary.** Then `summary`. A second signal writes one `error` record with `write(2)` and dies. SIGPIPE is ignored. |
| fatal signal (SEGV, BUS, ABRT, ILL, FPE) | dies by the signal | `{"status":"crash","signal":N,"phase":..}`, written with `write(2)` | one `error` line appended after the last flush. The handler runs on an alternate stack (stack overflow included), uses no stdio, and has an `alarm(2)` watchdog. |

**Volume** (debug level, synthetic CPU model with `--kernel-events on`): ~38k lines (~0.8 MB) for 24 tokens. CPU experts are 1 per call, so there are many expert kernel events. On Metal, experts are batched 64 per call. Expect about 600 kernel events per forward on the real model, which is roughly 100 bytes × 600 × 4 forwards per MTP step, or about 250 KB per step. A 256-token bench should produce a few tens of MB. The `info` level carries no per-layer or per-kernel events.

---

## 2. `DIAGNOSTIC_SUMMARY.md` sections

The headings are a contract (`diag_summary.SECTIONS`; the tests assert all 14). Percentiles are nearest-rank, so p50 ≤ p95 ≤ p99 ≤ max always holds.

| § | heading | contents |
|---|---|---|
| 0 | Verdict | Status, exit code, tokens, decode tok/s, **ms/step** p50/p99/max, ms/token p50/p99, run arena hit-rate, MTP acceptance, minimum memory free, swap delta, and a **flags** line. Flags cover: non-ok status, error events, step p99/p50 > 2×, engine slow steps, contaminating processes, free memory < 20%, swap growth > 64 MB, and arena hit-rate < 50%. |
| 1 | Run | Command line, engine build sha, schema, level, wall time, count of each event type, and unparseable lines (a truncated log). |
| 2 | Pre-flight contamination | memory free %, pressure level, swap, wired/compressed memory, weights-dir disk free and size. Then the **flagged process list**: a known model-server name holding ≥ 100 MB, another `nemo`, or any process above `--rss-threshold-mb` (default 2048). Then the top 10 processes by RSS. |
| 3 | Init | The `init` event as a table: backend, mmap sizes and start residency, arena budget/slots/IO, KV budget and bytes per token, GDP state, schedule and pattern, MTP, chunk, init time, RSS after init. |
| 4 | Throughput and per-token latency | Each prefill (tokens forwarded, reused, ms, tok/s); decode tok/s; TTFT; **per-step** latency (the stutter metric) and per-token latency, each with p50/p95/p99/max/mean and p99/p50; **step-time drift by quarter of the run** (the quarters partition every step). |
| 5 | Top-10 slowest steps | Ranked by **raw step time**. For each step: emitted tokens, step ms, ms/token, × the median step, arena misses / read MB / evictions in that step, **the slowest layer and slowest kernel inside the step's time window** `(t - us, t]`, and memory free % and swap from the closest sampler sample. Alignment uses `wall_epoch_us` + t against the sampler's ms wall clock. |
| 6 | Latency percentiles per layer | By (phase group, kind), then per layer id for the generate phases, sorted by p99 with a p99/p50 column (top 30). |
| 7 | Latency percentiles per kernel | By (phase group, kernel name): calls, p50/p95/p99/max, total, and share of all kernel time. |
| 8 | Expert arena | Run hit-rate (prefill + decode), decode-only hit-rate, prefetch issued/hit, evictions, bytes read, IO errors / exhausted, and **hit-rate and read MB per step by quarter**. |
| 9 | MTP speculation | Acceptance rate (from the summary and recomputed from token deltas), drafted/accepted/rejected, tokens per step, acceptance at depths 1–3. |
| 10 | Peak memory from logs | Peak KV+indexer bytes, GDP state, arena in use, engine RSS and footprint, sampler RSS, and mmap residency at start → end. |
| 11 | Memory-pressure timeline | min/max/avg of free %, swap, compressor and nemo RSS; pressure-level counts; swapins/swapouts/pageins/pageouts deltas; **swap delta from pre-flight to post-flight**; a timeline of up to 30 rows, **on the event log's clock** (so its `t` is directly comparable with §5 and §12). |
| 12 | Warn / error inventory | Every `error` and `warn` event (time, message, context), harness warnings, a run status without an error event, unparseable lines, and stderr lines that are not engine mirrors (e.g. ASan or Metal output). |
| 13 | Files | The directory listing with sizes. |

## 3. How to read a stutter

1. **§0 flags, then §4.** Work on **step** time, not per-token time.
   - With MTP on (the default whenever the model has a head), a step costs about the same whether it emits 1 or 4 tokens. Per-token variance there is acceptance variance (§9), not stutter.
   - Step p99/p50 near 1 with a low tok/s means the run is **uniformly slow**. Go to §7 for the kernel share.
   - Step p99/p50 ≫ 1 is a stutter. The quarter drift table separates **progressive** slowdown (the later quarters get worse: KV growth, arena thrash, memory pressure rising) from **sporadic** spikes (flat quarters with a few outliers).
2. **§5, the top-10 slowest steps.** These are the stutter evidence. Read each row left to right:
   - **High `arena misses` / `read MB` against the median step** means expert streaming. Confirm in §8: the hit-rate quarters drop when the routed set drifts beyond the arena, and `prefetch hits` show whether lookahead works. The fixes are a larger `--arena-mb`, more `--io-threads`, or a better predictor.
   - **Misses near 0 but slow** means compute or the system. The `slowest layer` / `slowest kernel` columns name the culprit (for example `experts@moe:34`, or `dsa_sparse_mqa@dsa:48` at a long context). The `mem free` and `swap MB` columns show whether the step coincided with pressure; cross-check the §11 timeline at that `t`.
   - **`mtp:-1` dominating** points at the MTP head's own work (draft cost). A step with `emitted` 1 that is no slower than the median is low acceptance, not a stall.
3. **§6 per layer, p99/p50 column.** A single layer id with a large ratio is a local problem: one MoE layer whose experts keep missing, or a DSA layer at a long context. A whole kind with large ratios is systemic: GPU contention, or synchronisation (each Metal op is one command buffer plus a wait; see REPORT-metal-wiring §8).
4. **§7 per kernel.** `share` says where the time goes. A kernel whose `max` ≫ `p99` had a one-off stall: the GPU was busy with another process, or a page fault on first touch of an mmap. Compare with §10 residency, which shows how much of dense.bin was resident at start.
5. **§11 memory timeline, and §2 again.** Free % falling through the run, swap growth, or swapouts > 0 mean the box was paging, and the run is not a clean engine measurement. If §2 lists contaminating processes (on this host it found `splash serve-native` at 6.2 GB RSS, plus Hermes and LM Studio), re-run after unloading them before blaming the engine.
6. **§12.** Errors come first. A `slow step` warning carries `fwd0`/`fwd1`, so `layer`/`kernel` events with those `fwd` values in `events.jsonl` give the full per-op breakdown of that step.

For one step at full resolution: `grep '"fwd":1234,' events.jsonl` lists every layer and kernel of forward 1234 in execution order.

---

## 4. CLI

```
nemo chat  --weights-dir DIR [--backend cpu|metal] [--log-file F] [--chunk N] [--max-tokens N] [--system TEXT]
           [--reasoning-effort low|high|max] [--echo]          # stdin lines = user turns; /stats /reset /quit
nemo bench --weights-dir DIR --tokens N --prompt T [--backend ...]
common:    --log-level L  --kernel-events auto|on|off  --summary-file F  --ctx N (8192)  --arena-mb N (16384)
           --io-threads N (4)  --no-prefetch  --mtp auto|on|off  --temp/--top-p/--min-p/--seed  --kernels-dir DIR
           --tekken PATH  --stall-factor X (3)
```

**chat**
- The whole conversation is re-encoded each turn with the Mistral v5 template and the n4-v6 tokenizer (`<weights-dir>/tekken.json`).
- Without MTP, the cached prefix is reused when the new ids strictly extend it. Otherwise the slot is reset and a `prefix` event is logged.
- A reply's leading `[THINK]…[/THINK]` goes back into the history as a think chunk.
- Output is streamed to stdout per step. Control tokens are hidden; `[THINK]` is shown.

**bench**
- Prompt: deterministic ids drawn above the special-token range, with BOS first.
- Generates exactly ≥ N tokens and ignores EOS; with MTP it may overshoot by up to 3.

**Defaults**
- `--backend cpu` on the CLI: it is the bitwise-golden path. The harness defaults to `metal`.
- `--mtp auto` turns MTP on when the model has a head.
- Sampling uses the model-card defaults (T 1.0, top_p 1.0, min_p 0.005).

**`tools/live_diag.sh`**

```
tools/live_diag.sh --weights-dir DIR [--mode bench|chat] [--tokens N] [--prompt T] [--chat-prompt TEXT]... [--prompt-file F]
                   [--backend metal] [--log-level debug] [--interval 2] [--out logs] [--rss-threshold-mb 2048]
                   [--nemo PATH] [--no-build] [-- extra nemo args]
```

**Pre-flight.** Writes `preflight.txt` (raw) and `preflight.json`:
- memory_pressure, swap, vm_stat;
- df / ls / du of the weights dir;
- the top 25 processes by RSS;
- git HEAD.

Contamination, swap in use (> 1 GB), free memory < 30%, and a missing weights dir each produce a **loud yellow warning, and the run continues**.

**During the run.**
- **Sampler.** Every `--interval` s it appends to `samples.jsonl`: the wall time (ms resolution, via perl `Time::HiRes`), memory free % (`memory_pressure -Q`), pressure level (`kern.memorystatus_vm_pressure_level`), swap used, the full vm_stat counters, and nemo's pid and RSS. It finds nemo by its unique `--log-file` argument. It exits by itself when the harness process is gone, even after `kill -9` (tested), so it is never orphaned.
- **Engine.** Runs in the foreground, so interactive chat works. stdout/stderr are tee'd (`tee -i`, which survives Ctrl-C).

**Ctrl-C / TERM / HUP.** nemo stops gracefully and writes its summary. The harness traps INT, TERM and HUP, carries on to post-flight, and still builds the report.

**After the run.** Writes `postflight.json` and `harness.json` (argv, exit code, times, warnings), builds the summary, and prints §0 to the terminal. It exits with nemo's exit code.

## 4b. Independent review round

An independent reviewer read the full diff. It found 8 defects plus one minor risk, and all 9 are fixed (commit `d1fd007`):

| # | defect | fix |
|---|---|---|
| 1 | MTP made low-acceptance steps look like stutter, because the detector, verdict and top-10 used per-token time | Raw step time throughout (§1, §2) |
| 2 | Error context always read `layer -1` (unwinding cleared it), and the destructor-path emit could terminate on bad_alloc | `last_layer`; no emit while unwinding; catch |
| 3 | Prefill could not be interrupted; a second Ctrl-C lost the summary; SIGHUP and SIGPIPE were unhandled | `Interrupted` at the forward boundary; second-signal record; HUP handled; PIPE ignored |
| 4 | Crash handler `fflush` could deadlock; no alt stack | No stdio, `sigaltstack`, `alarm(2)` |
| 5 | Log writes spilled inside timed layers | In-memory buffer flushed at step boundaries |
| 6 | A killed harness orphaned the sampler | EXIT/TERM/HUP traps; the sampler checks that the harness is alive |
| 7 | Quarter tables dropped the remainder steps | `i*n//4` boundaries |
| 8 | Samples had 1 s resolution, and the timeline used a different t0 | ms wall clock; timeline on log time |
| 9 | Summarizer held every event as a dict | Compact tuples for layer and kernel events |

Each fix has a regression test, except #4, #5 and #9 (structural).

## 5. Interface changes

- `src/core/model.hpp` (new; nothing else changed):
  - `enum class LayerKind`, `layer_kind_name()`;
  - `class ForwardObserver` (`forward_begin/end`, `layer_begin/end`);
  - `EngineConfig::observer` (default `nullptr`).
- `src/core/model.cpp`:
  - `ProfScope` takes an optional observer, block, layer id and kind;
  - `forward()` calls `forward_begin/end`;
  - the readout scope is now a braced block (the same statements);
  - `mtp_step` reports `LayerKind::Mtp`.

  With no observer and no profiling, the code path is unchanged.
- The metal backend is unchanged. Kernel timing wraps it from outside through `EngineConfig::backend_factory` (`TimedBackend`), which forwards `register_region`, `check_dims` and `expert_batch`.

## 6. Existing suites after the final commit

| suite | result |
|---|---|
| `tests/run_orchestrator.sh all` | 12/12 + 12/12, **golden transcripts unchanged** (`1147 1312 1886 …`, `146 203 828 …`) |
| `tests/run_metal.sh all` | 9/9 + 9/9 (78 checks each) |
| `make -f tests/kvsam.mk test-kvsam test-kvsam-san` | 18/18 + 18/18 |
| `make test-router` | 17/17 |
| `make test-gdp` | 38/38 |
| `make -C kernels/dsa test` | 55/55 |

`make test` was not run in full: `test-core` and `test-tokenizer` read the real weights and `tekken.json`, which is forbidden here (as in REPORT-metal-wiring §7).

## 7. Verbatim test output

`tests/run_diag.sh all`, Apple M5 Max, exit 0. Absolute paths shortened to the repo root.

```
== build nemo
diag_synth: cpu model, 2934 tensors -> build/diag/cpu
diag_synth: metal model, 2934 tensors -> build/diag/metal
== run test_diag (opt)
    chat: 2 turns, 20 tokens, 28 events
[PASS] chat REPL: piped prompt -> tokens, /stats, 2 turns              78.3 ms
    chat (MTP auto): drafted 33, acceptance 0.000
[PASS] chat REPL: MTP auto, default info level                         83.8 ms
    bench: 38068 events (3537 layer, 34454 kernel, 22 token), 180.4 tok/s, arena hit 72.4%
[PASS] bench: JSONL schema + accounting identities                    229.9 ms
[PASS] bench: log levels / kernel-events auto                          46.4 ms
    errors: missing-dir / usage / empty-dir / capacity-after-6-tokens / in-layer IO error @moe:21 all summarised
[PASS] error paths -> summary with error inventoried                   99.2 ms
nemo: warn: interrupted by signal {"phase":"decode"}
nemo: warn: interrupted by signal {"phase":"prefill","pos":1024}
[PASS] signals: SIGINT graceful, SIGSEGV crash record                3154.0 ms
[PASS] summarizer: percentiles / top-10 / hit-rate math                46.2 ms
    harness bench: build/diag/opt_logs/20261217-232423 (2 samples, 6 flagged process(es) on this host)
[PASS] harness: live_diag.sh bench -> DIAGNOSTIC_SUMMARY.md          1606.2 ms
[PASS] harness: chat piped + engine error path                       2981.0 ms
[PASS] harness: kill -9 leaves no orphaned sampler                   5579.4 ms
    metal: 5.6 tok/s decode, 7 kernel names, 13333 kernel events
[PASS] metal backend: kernel events + summary                        2469.1 ms
11/11 tests passed, 484 checks, 0 failed
== build nemo_san
diag_synth: cpu model, 2934 tensors -> build/diag/cpu
diag_synth: metal model, 2934 tensors -> build/diag/metal
== run test_diag (san, --quick)
    chat: 2 turns, 20 tokens, 28 events
[PASS] chat REPL: piped prompt -> tokens, /stats, 2 turns             635.6 ms
    chat (MTP auto): drafted 33, acceptance 0.000
[PASS] chat REPL: MTP auto, default info level                        353.6 ms
    bench: 38068 events (3537 layer, 34454 kernel, 22 token), 48.2 tok/s, arena hit 72.4%
[PASS] bench: JSONL schema + accounting identities                    724.7 ms
[PASS] bench: log levels / kernel-events auto                         178.7 ms
    errors: missing-dir / usage / empty-dir / capacity-after-6-tokens / in-layer IO error @moe:21 all summarised
[PASS] error paths -> summary with error inventoried                  377.7 ms
nemo: warn: interrupted by signal {"phase":"decode"}
nemo: warn: interrupted by signal {"phase":"prefill","pos":304}
[PASS] signals: SIGINT graceful, SIGSEGV crash record                3201.4 ms
6/6 tests passed, 172 checks, 0 failed
```

What the tests establish:
- **chat** consumes a piped prompt over 2 turns, prints tokens, and runs `/stats`.
- **bench** produces a schema-valid JSONL (first `log_open`, last `summary`, monotonic `t`, only documented events, 32 GDP ids + 8 DSA ids, every op class as a kernel event) in which the accounting identities of §1 hold.
- **Every error path** ends with a summary and the error inventoried:
  - missing dir, usage error, a dir with no manifest;
  - capacity exhausted after 6 tokens;
  - an I/O failure inside MoE layer 21 (expert spans pointed past EOF);
  - SIGINT in decode and in prefill;
  - SIGSEGV (crash record, and the summarizer reads the crashed log).
- **`DIAGNOSTIC_SUMMARY.md`** has all 14 sections with sane values: ordered percentiles in every table, a top-10 of at most 10 rows sorted by step time, hit-rates within 0–100%, free % min ≤ avg ≤ max, every flagged process listed.
- **Summarizer math on hand-made logs:**
  - nearest-rank 50/95/99/100 of 1..100 ms;
  - top-10 = steps 100..91, each attributed the correct layer;
  - an MTP log where the single 5× step ranks first and 1-token median-cost steps read 1.0×;
  - 7 steps fill the quarter tables.
- **The harness** leaves no orphan after `kill -9`.
- **On Metal**, kernel events default to on and cover every op class.
- The ASan/UBSan build passes the engine-facing subset.

"6 flagged process(es) on this host" is real. The pre-flight found `splash serve-native` (6.2 GB), Hermes, LM Studio and splash helpers resident on this machine while the tests ran. Those are exactly the processes to unload before a live run.

## 8. Gaps and things not verified

1. **No real-model run (by constraint).** Not measured on the real model: logging overhead, event volume, and whether the defaults are right (`--arena-mb 16384`, `--ctx 8192`, `--io-threads 4`). On the synthetic CPU model, debug logging with kernel events costs about 0.2 ms per token. The per-forward volume estimate (about 600 kernel events) is extrapolated from the synthetic model's ~726.
2. **Kernel times are host wall time around synchronous ops.** On Metal that means commit + wait per command buffer, which includes dispatch overhead and queueing behind other GPU users. It is not the GPU execution time. Once per-layer or per-forward command buffers land (REPORT-metal-wiring §8), `TimedBackend` must read `GPUStartTime`/`GPUEndTime` (or counter sample buffers), or kernel events will collapse to one per command buffer.
3. **The arena reader does not use `F_NOCACHE`.** The engine constructs `PreadReader(path)` with `no_cache = false`; `init.arena.reader_nocache: false` records this. On the real run, streamed expert reads go through the unified buffer cache, and file-backed pages can grow and add memory pressure. Watch §11 (free %, compressor) during long runs. This is an engine change and is not made here.
4. **`WeightStore` does not validate `expert_ranges` against the file size**, although it does validate tensor offsets. A corrupt span surfaces only mid-run as "arena fetch failed" (that is how the in-layer error test triggers it). Suggested: check the ranges at load.
5. **Chat prefix reuse works only with MTP off, and only when the ids match exactly.**
   - With MTP, `MtpSession::start` resets the slot, so every turn re-prefills the whole conversation (`phase prefill reused: 0`).
   - Without MTP, re-encoding the decoded reply may not reproduce the generated ids. The synthetic tokenizer always mismatches; this shows as a `prefix` reset event.
   - Turn latency in chat therefore includes a full re-prefill. Use `bench` for stutter diagnosis.
6. **The empty-reply and think-chunk history fix is verified by review only.** The random synthetic model cannot be made to emit EOS or `[THINK]` first.
7. **Signal handlers use `snprintf`**, which is not strictly async-signal-safe (the formatting buffer is local). The handler has a 2 s `alarm` watchdog against a hang. Events still pending in memory at a crash (the current step) are lost by design: the handler never touches stdio.
8. **Pre-flight probes.**
   - `memory_pressure -Q` is undocumented (observed output: "System-wide memory free percentage: N%"). If it prints nothing parseable, the value is `null`.
   - The heavy-process list is a name regex on the executable and its first 3 args, plus the RSS threshold. Unknown model servers are caught only by RSS.
9. **The reasoning effort defaults to `high`** (`--reasoning-effort`). The real tekken.json `model_settings_builder` default was not read (F10).
10. **One sequence slot.** There is no batching, and no image input in chat.
11. **The summarizer keeps layer and kernel events as tuples** (about 100 B each). A multi-hour debug chat could still need a few hundred MB in python after the run. Use `--log-level info` for long chats.
