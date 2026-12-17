# REPORT: Metal command-buffer batching for decode

Branch `metal-batching`, code commit `88cf924`, on top of `8278fd8`. Synthetic models only: no weights file was opened. The largest buffer is the 17.4 MB synthetic `dense.bin`. The largest allocations of our own are the 4 MB activation-arena chunks and the 4 MB const buffers.

## Result

| decode, synthetic model (`build/diag/metal`), `nemo bench --prompt 64 --tokens 64 --mtp off`, p50 ms/step, interleaved A/B runs | CPU | Metal | Metal / CPU |
|---|---:|---:|---:|
| before (`8278fd8`, one command buffer + wait per op) | 4.94–4.99 | 67.8–67.9 | **13.7×** |
| after (this branch) | 4.93–5.08 | 3.47–3.61 | **0.71×** |

- Metal decode is about **19× faster** than before and now **beats the CPU** on the synthetic model. The target was ≤ ~2× CPU.
- Prefill of 64 tokens: CPU 250 ms; Metal 148–151 ms before, 20–26 ms after.
- The CPU path is unchanged: same p50 on both builds, and the bitwise golden transcripts of `tests/run_orchestrator.sh` are unchanged.
- In `tests/run_metal.sh` (best of 3, no diag logging) the ratio is 3887 / 4734 µs = **0.82×**.

Every suite passes:

| suite | result |
|---|---|
| `tests/run_metal.sh all` | opt and ASan/UBSan: 11/11 tests, 134 checks |
| `tests/run_diag.sh all` | 11/11 tests, 518 checks; san 6/6, 173 checks |
| `tests/run_orchestrator.sh all` | 12/12 tests, 193 checks |
| `tests/kvsam.mk` | `test-kvsam` and `test-kvsam-san` pass |
| root Makefile | `test-router`, `test-router-san`, `test-gdp` pass |
| kernel suites | `kernels/dsa` and `kernels/mxfp4` `make test` pass |

`make test-core` was not run: it needs a real weights directory. It exits on its usage message without opening anything.

## 1. Profile first: the round-trip hypothesis

**Probe.** `tools/metal_rt_probe.mm` is standalone: no model, one 64×64 matvec kernel. Medians on the M5 Max:

| | wall | GPU |
|---|---:|---:|
| empty command buffer, commit + `waitUntilCompleted` | 16.5 µs | |
| 1 dispatch per command buffer | 161.5 µs | 8.6 µs |
| 10 dispatches in one command buffer | 23.2 µs / dispatch | |
| 100 dispatches in one command buffer | 7.17 µs / dispatch | 4.94 µs |
| 500 dispatches in one command buffer | 2.10 µs / dispatch | 1.57 µs |

Stage-boundary timestamp counters are available; dispatch-boundary counters are not. Per-op GPU timing therefore needs one compute encoder per op (§5).

**Engine, before.** Run: `nemo bench --backend metal --kernel-events on --log-level debug`, saved as `build/prof/before_metal.jsonl`.

- 493 backend ops per decode step. Every one takes **130–167 µs**, regardless of size: GDP `matmul_bf16` 131 µs, `gdp_mixer` 150 µs, `experts` 140 µs.
- Kernel sum per step: 66 958 µs, against a forward of 67 456 µs.
- The per-op time is the command-buffer round trip. The GPU work itself is 2–15 µs.
- Hypothesis confirmed. The host glue between ops (norms, wide residual, MoE combine) was also host code that needed every op's output back immediately.

## 2. Design

### 2.1 Execution contract (`src/core/backend.hpp`)

There are two modes:

- **Synchronous** (the default, and always the CPU mode): every op returns with its outputs in host memory.
- **Deferred** (`set_deferred(true)`): the model enables it on Metal. Ops are enqueued in issue order into one open command buffer.
  - The encoder is serial (`MTLDispatchTypeSerial`) and the buffers are hazard-tracked, so each op sees every earlier op's writes.
  - `submit()` commits and returns a monotonically increasing ticket. `wait(t)` blocks until every command buffer with ticket ≤ t has completed. `flush() = wait(submit())`.
  - An op whose outputs all lie in registered memory may return before it runs.
  - An op with any staged output (a plain host pointer) flushes before returning, so callers that pass plain vectors still get synchronous semantics.

Wrappers that don't forward `set_deferred` keep their inner backend synchronous. Examples: the test `LockstepBackend`/`TapBackend`/`SyncMetal` wrappers, and anything written before this round.

The glue that used to be host loops is now backend ops: `wide_read_norm`, `wide_write`, `rmsnorm`, `layer_norm`, `ffn_act`, `add`, `moe_combine`.

- On the CPU their default implementations are the exact old host loops, in the same order, so the CPU golden is bitwise unchanged.
- On Metal they are kernels in `kernels/backend/glue_kernels.metal`. Once they ran on the GPU, nothing in a forward needs a per-op readback.

### 2.2 Granularity: per step, split at the MoE routing points

A decode step is **one stream of 845 ops (1 069 dispatches) in 85 command buffers with 29 host waits**. Before, it was 845 command buffers and 845 waits, counting the glue ops as GPU ops. Counts come from `BatchStats` in `test_timing`.

Data-dependent routing forces the host sync points. The expert arena is host-managed: the host must know the top-k experts to fetch and pin them, and to prefetch layer N+1. So each MoE layer needs its router logits on the host once.

The model hides that round trip behind GPU work:

```
per MoE block (28 per step):
  cb A: [... previous block's tail ...] + shortcut wide_read_norm + router gate + lookahead gate (N+1)
        + down projection                                   -> submit (ticket r)
  cb B: mixer (GDP or DSA, all its ops) + FFN read + shared expert          -> submit
  host: wait(r)  -- returns while cb B still runs; select experts, prefetch N+1, fetch + pin
  cb C: batched experts (3 dispatches)                       -> submit (ticket p; pins held)
        then moe_combine, rmsnorm, up projection, add, wide_write ... continue into the next cb A
readout: wide_read_norm + logits -> one final wait (29th)
```

- **Expert pins** are released only after a later wait covers the dispatch that reads them (`pins_`, `sync_to`), so the arena can never evict a slot the GPU is still reading.
- **Large prefill chunks.** Those with more than `expert_batch` (64) experts per layer wait in place between batches, because the arena needs those slots back.
- **Errors.** Every exit path, including exceptions, goes through `abort_pending()`, which waits for in-flight work and releases the pins. The `reset`, `snapshot_gdp` and `restore_gdp` paths call `sync_all()` before the host touches GDP state.

**Alternatives considered:**

- **One command buffer per step.** Impossible without GPU-side routing plus a GPU-visible expert table (see the gaps).
- **One command buffer per layer.** Strictly worse than the above: it adds waits without removing any.
- **2–3 buffers in flight.** This falls out of the scheme: cb A, B and C of one layer overlap the host routing. More parallelism isn't available, because the ops of one token form a dependency chain.

**Batched MXFP4 experts.** `mxfp4_matvec_f32_batched` handles all expert calls of a batch in one dispatch for w1, one for the activation and one for w2. The grid is `(N/nsg, n_calls)`, with a per-call table of byte offsets into the arena buffer and element offsets into the workspace. The arithmetic is the same as `mxfp4_matvec<float>`, and the test asserts it is bitwise equal to the per-call path.

### 2.3 Memory strategy: everything a kernel touches is bound in place

| data | how it reaches the GPU |
|---|---|
| weight mmaps, KV/indexer planes, GDP state store, expert arena | registered regions: one no-copy `MTLBuffer` each (unchanged from metal-wiring) |
| **activations** (streams, projections, MoE buffers, DSA scratch) | new `PageArena` (`src/core/page_arena.hpp`): a bump allocator over page-aligned mmap'ed 4 MB chunks. Each chunk is registered once when created (`on_chunk`). The arena is reset at the start of each forward, after `sync_all()`. Chunks are reused across forwards and unmapped only at destruction. |
| load-time FP8 scales/codes | a second `PageArena` (1 MB chunks), also registered: these used to be per-call staged deques |
| small immutable vectors (norm weights, connection logits, GDP conv taps/A_log/dt_bias, indexer LN, lat_norm, final norm, readout logits) | `register_const`: copied once into pooled 4 MB+ const buffers |
| per-call host tables (expert call tables, combine routes) and any unregistered pointer | the staging bump allocator. It is reset only when no command buffer is in flight. |

What still reaches the host per step: router logits plus lookahead logits (28 × 2 rows of E floats, read in place because they live in the workspace), and the final logits (2048 floats). There is no other readback.

## 3. Before/after per op class

### 3.1 Decode µs per step, by op class

Diag bench events: `nemo bench --prompt 64 --tokens 32 --mtp off --log-level debug --kernel-events on`.

- **Before:** layer wall time, which with synchronous ops equals op time.
- **After, CPU:** layer wall time.
- **After, Metal:** GPU busy time summed from per-op timestamps. In deferred mode a layer's wall time only covers host issue.

| op class | CPU before | Metal before | CPU after | **Metal after (GPU)** | ops/step before → after (Metal) |
|---|---:|---:|---:|---:|---:|
| GDP (32 layers) | 997 | 34 409 | 1 110 | **1 291** | 256 → 320 |
| DSA / attn (8) | 3 374 | 12 475 | 3 630 | **995** | 88 → 112 |
| MoE (28) | 338 | 19 346 | 399 | **1 281** | 140 → 391 |
| dense FFN (4) | 16 | 1 037 | 24 | **63** | 8 → 20 |
| readout | 31 | 134 | 34 | **18** | 1 → 2 |
| forward, events on | 4 785 | 67 456 | 5 299 | 6 417 | 493 → 845 |
| **forward, events off (p50, A/B above)** | 4 940 | 67 900 | 4 950 | **3 550** | |

About the CPU "after" column:

- The CPU-after figures run about 10% above the CPU-before ones.
- That is diag event overhead: the glue ops now emit 929 kernel events per step instead of 577.
- With events off, the CPU is identical on both builds.

### 3.2 Three-way timing table from `tests/run_metal.sh`

`test_timing`, best of 3. The middle columns are Metal synchronous through the `SyncMetal` wrapper: one command buffer per op, same kernels.

| op class | prefill64 CPU | prefill64 Metal/op | prefill64 Metal batched (GPU) | decode CPU | decode Metal/op | decode Metal batched (GPU) |
|---|---:|---:|---:|---:|---:|---:|
| GDP | 61 944 | 74 003 | 5 743 | 982 | 53 219 | 1 331 |
| DSA | 165 192 | 26 312 | 2 088 | 3 412 | 20 530 | 956 |
| MoE | 13 820 | 50 806 | 2 558 | 252 | 45 357 | 1 280 |
| dense FFN | 941 | 3 029 | 69 | 14 | 3 228 | 54 |
| readout | 40 | 325 | 7 | 33 | 311 | 7 |
| forward wall | 243 934 | 173 464 | **9 246** | 4 734 | 140 229 | **3 887** |

The per-op mode is slower than "before" (140 ms versus 68 ms per step) because the glue now runs as 352 more GPU ops, each with its own round trip. That is the point of batching: moving glue to the GPU only pays off once the round trips are gone.

## 4. Achieved ratio, and why it isn't lower

**Metal/CPU decode = 0.71× (bench p50, 3.55 versus 4.95 ms).** In the test harness it is 0.82×.

**Why the synthetic Metal step still costs 3.5 ms.** The step is dispatch-bound, not compute-bound. The mini model has dim 64, so every matvec moves a few KB.

- 1 069 dispatches at about 1.6–2 µs each of GPU fixed cost (probe: 1.57 µs/dispatch at depth 500) is about 1.7–2.1 ms.
- Add 29 host sync points. Each one is a wake-up, plus top-k plus arena pin on the host, plus encoding of the next command buffer.
- Per-op GPU time for small ops is 2–5 µs (§7 of the harness summary below: `add` 2 µs, `wide_write` 3 µs, `matmul_bf16` p50 2 µs).

The CPU, by contrast, spends 70% of its step in the scalar reference DSA (16×256 query heads, 3.4 ms). That is the one place where the synthetic model has real-size per-head work. So on this model Metal wins on DSA (≈1.0 versus 3.4 ms) and loses on GDP and MoE, which are dispatch-count-bound (1.3 ms GPU versus 1.0 / 0.25 ms CPU).

**Real-size projection.**

- The fixed per-step cost measured here (≈ 3.5 ms for 1 069 dispatches and 29 waits) does not grow with model width: the dispatch count depends on the layer count and op structure, not on dims.
- At real size the bandwidth term dominates. Each step reads the active non-expert weights plus 28 × top-10 MXFP4 experts (≈ 935 MB at 3.34 MB each; design-notes §2).
- At the measured 300–365 GB/s cache-warm matvec rate (design-notes §2), the expert part alone is ≈ 2.6–3.1 ms. Each further GB of active dense weights adds ≈ 3 ms.
- So the batching floor is roughly 10–30% of a real decode step. The rest is bandwidth (plus NVMe on arena misses), which no amount of batching changes.
- The CPU reference backend is a scalar correctness oracle. At real size it would be orders of magnitude slower than the GPU, so on real weights the Metal/CPU ratio will be far below the 0.71× measured here.

What would lower the floor further (not needed for the target): fusing the six GDP input projections into one matvec, fusing `wide_read_norm` into the following matvec, and fusing the MoE tail (combine → rmsnorm → up → add → write). That cuts dispatches roughly by half. GPU-side routing would remove 28 of the 29 waits (see the gaps).

## 5. Metal kernel events in the diag log

How the events are produced:

- `TimedBackend` (`src/diag/tracer.cpp`) now turns on device timing when kernel events are actually written (`--log-level debug`).
- Each op gets a sequence number at issue. The Metal backend opens one compute encoder per op, with stage-boundary timestamp samples (pooled `MTLCounterSampleBuffer`s, 4 096 samples each).
- When a command buffer completes, the samples are resolved to µs. GPU ticks are calibrated against `steady_clock`; on this OS `sampleTimestamps`' CPU side is in ns, not mach ticks, so the earlier mach-timebase conversion was 41.7× off and was replaced.
- Times are matched back to their op by sequence number and emitted as `kernel` events with `"clock":"gpu"`. CPU kernel events carry `"clock":"host"`, which is documented in the schema comment in `src/diag/log.hpp`.
- Attribution:
  - Router and down projections issued before the mixer are tagged `moe` through the new `ForwardObserver::attribute_begin/attribute_end` hooks.
  - The MTP head's ops are tagged `mtp`.
  - `test_diag.py` asserts there are no `none` kinds and that the r=16 router matmul is `moe`.
  - It also asserts that the per-forward GPU kernel sum is ≤ the forward wall time + 5% + 50 µs, and that every kernel event of a forward is emitted before its `forward` event.

The cost of timing is real, which is why timing is enabled only when the events are written:

- 845 encoders instead of 85 command buffers' worth.
- Decode went from 3.55 to ~6.4 ms per step with `--kernel-events on --log-level debug`.

**Harness run.** Command:

```
tools/live_diag.sh --weights-dir build/diag/metal --backend metal --tokens 64 --prompt 64 --no-build --out build/harness -- --ctx 512 --arena-mb 64
```

Output: `build/harness/20261218-001826/DIAGNOSTIC_SUMMARY.md`. MTP was on (auto); kernel events were on. Excerpt:

```
## 0. Verdict
| status | ok |
| generated tokens | 64 |
| decode tok/s | 74.88 |
| ms/step p50 / p99 / max | 13.75 / 18.81 / 18.81 |
| arena hit-rate (run) | 99.9% |
| event counts | bench 1, forward 121, init 1, kernel 109379, layer 9079, ... token 60 |

## 7. Latency percentiles per kernel
| phase | kernel | calls | p50 | p95 | p99 | max | total ms | share |
|---|---|---|---|---|---|---|---|---|
| generate | matmul_bf16 | 57282 | 0.002 | 0.004 | 0.035 | 0.354 | 185.1 | 35.5% |
| generate | gdp_mixer | 3840 | 0.018 | 0.021 | 0.023 | 0.474 | 69.4 | 13.3% |
| generate | wide_read_norm | 12120 | 0.005 | 0.005 | 0.005 | 0.304 | 59.2 | 11.4% |
| generate | dsa_sparse_mqa | 1143 | 0.033 | 0.036 | 0.037 | 0.088 | 38.4 | 7.4% |
| generate | experts | 3543 | 0.007 | 0.007 | 0.012 | 0.310 | 26.8 | 5.1% |
| generate | wide_write | 8640 | 0.003 | 0.003 | 0.003 | 0.296 | 26.6 | 5.1% |
| generate | dsa_indexer_topk | 1143 | 0.014 | 0.027 | 0.029 | 0.309 | 22.1 | 4.2% |
| generate | rmsnorm | 4092 | 0.004 | 0.004 | 0.005 | 0.300 | 17.4 | 3.3% |
| generate | moe_combine | 3543 | 0.003 | 0.004 | 0.004 | 0.302 | 13.1 | 2.5% |
| generate | ffn_act | 4023 | 0.002 | 0.002 | 0.002 | 0.299 | 8.7 | 1.7% |
| generate | add | 3909 | 0.002 | 0.002 | 0.002 | 0.295 | 8.3 | 1.6% |
| generate | layer_norm | 1143 | 0.006 | 0.007 | 0.008 | 0.017 | 7.1 | 1.4% |
...
```

The before-run of the same table showed every kernel at 130–167 µs, which was the round trip. The percentiles now show actual GPU time.

How to read this run:

- **Step time.** The 13.75 ms/step includes MTP: on the random model it drafts 3 tokens per step with 1.7% acceptance, so every step runs 3 MTP head passes plus a 4-token verify. It also includes kernel-event overhead.
- **The ~0.3 ms max for most kernels** is the first op after a host wait. The GPU drops its clocks while idle and the first encoder pays for the ramp (see the gaps).
- **Contamination.** The harness flagged the machine as contaminated: other model processes were resident, and swap was 1.6 GB at start but unchanged during the run. The run itself is clean: 0 errors, 0 warnings, and a swap delta of 0.

`tests/run_diag.sh` (metal test) on the same model: 65.9 tok/s, 14 kernel names, 22 749 GPU-clock kernel events.

## 6. Equivalence

Every cross-backend assertion of `tests/run_metal.sh` still holds at its old tolerance. **No assertion was relaxed.**

| check | before this round | after |
|---|---|---|
| e2e logits, conditioned model (tol 1e-3) | 1.43e-5 | **1.43e-5**, rel-L2 1.72e-7 |
| greedy transcript Metal vs CPU | identical | identical |
| greedy MTP transcript Metal vs CPU, and vs Metal target-greedy | identical | identical |
| Metal chunk 1 vs chunk 64 | bitwise | bitwise |
| oracle-draft and sampled rollback caches vs fresh Metal prefill | bitwise | bitwise |
| FP8 / lower-bound variants (envelope 0.25 / 5e-3) | 5.05e-2 / 8.06e-4, 3.25e-2 / 4.13e-4 | unchanged, transcripts identical |
| KV bytes identical after 52 positions | 99.9995% | 99.9995% |

**The fp-ordering issue that came up.**

The first batched version computed the GPU norms (`wide_read_norm`, `rmsnorm`, `layer_norm`) in fp32 with `simd_sum` and `rsqrt`. That moved the conditioned e2e witness from 1.43e-5 to **1.41e-2**, failing the 1e-3 tolerance; GDP state drifted 3.4e-2.

I found the cause with a test-only hybrid backend that runs a masked subset of the glue ops on the host:

- Host `wide_read_norm` alone restored 1.43e-5.
- `wide_read_norm` feeds a **bf16 rounding** of the read (the model's quantizer). A ~1e-7 change in the norm flips a bf16 rounding now and then, and the model amplifies that flip (the chaos discussed in REPORT-metal-wiring §4).

Rather than relax the witness, the GPU norms now reproduce the CPU's f64 accumulation:

- double-float (hi+lo fp32) sums of squares, with `two_sum`/`two_prod` and an ordered threadgroup combine;
- a Newton-refined `rsqrt` in double-float, rounded once;
- `layer_norm` with double-float mean and variance;
- the whole file compiled with `#pragma METAL fp contract(off)` to match the CPU's `-ffp-contract=off`;
- read/write coefficients (`sigmoid` of the connection logits) computed on the host, once per op, exactly as the reference does.

Result, from the lockstep test (every forward op on both backends, identical inputs) over three model variants:

| glue op | elements compared per model | bits differing |
|---|---:|---:|
| `wide_read_norm` | 284 416 | 0 |
| `wide_write` | 608 256 | 0 |
| `rmsnorm` / `layer_norm` | 61 952 | 0 |
| `add` | 78 848 | 0 |
| `moe_combine` | 39 424 | 0 |
| `ffn_act` | 95 744 | ~46% (max rel 8e-6) |

`ffn_act`'s `tanh` is Metal's, not libm's. It is within the per-op bound (5e-4) and does not move the e2e witness.

The norm tests assert < 1e-6 relative error with the bit-difference count printed, so a rare 1-ulp final rounding would be reported, not hidden. None was observed.

## 7. Tests added

All in `tests/test_metal_equiv.cpp`; 11 tests, 134 checks, opt and ASan/UBSan.

| test | what it covers |
|---|---|
| **glue ops** | Each glue op, Metal vs CPU at D 64 and 3072, with bit-difference counts. Also checks that a token with no MoE calls is zeroed by `moe_combine`. |
| **deferred contract** | A 3-op dependent chain (with a WAR hazard) on registered memory gives 1 command buffer and 1 wait. Outputs are untouched before submit/wait and correct after. A staged output is written before return. Tickets are monotonic. A `register_const` snapshot equals per-call staging. Batched experts take 3 dispatches, per-call take 3×NC, and the outputs are bitwise equal. |
| **lockstep** | Now also covers the 7 glue ops (the table above). Asserts each is called and within tolerance; `wide_write`, `add` and `moe_combine` must match bitwise. |
| **pins** | `ExpertArena::pinned_slots()` (new accessor) == 0 after deferred forwards, MTP verify and rollback, and invariants are clean. |
| **timing** | CPU vs Metal-per-op vs Metal-batched; GPU time per class through a `ForwardObserver` that maps op sequence numbers to layer kinds; `BatchStats`. Asserts batched waits ≤ MoE layers + 3 per step, command buffers ≤ 3 × MoE layers + 4, and that batched is faster than per-op. |

`tests/test_diag.py` adds the glue kernel names, `clock` = host/gpu, no unattributed Metal kernels, router attribution, and the GPU-sum ≤ forward-wall identity.

## 8. Frictions F8 / F10 / F11 / F12

None of them are on the batching path, so all four are left. Reasons:

| friction | status |
|---|---|
| **F8** arena-raw-spans | Left. The batched expert kernel addresses spans as byte offsets into the one arena buffer, using the `ExpertShape` part offsets that `ExpertLayout` derives. That works unchanged. Moving the offsets into the manifest is still a converter-format change. |
| **F10** tokenizer ignores config sections | Left. Not on the compute path, and the real `tekken.json` may not be read here. |
| **F11** GDP Python-ref module constants | Left. The C++ reference (explicit dims) is the oracle for both backends. |
| **F12** converter MTP layer 72 | Left. A converter + engine change made together. MTP runs batched like the trunk (`mtp_step` uses the same workspace and the same MoE pipeline). |

## 9. Gaps and caveats

1. **28 host waits per step remain.** That is one per MoE layer, because routing and arena pinning are host-side. Removing them needs:
   - top-k selection on the GPU (a small kernel, E=512);
   - a GPU-visible expert→slot table;
   - arena eviction that does not depend on the host knowing the selection before encoding.

   Prefetch could then run one layer behind. This is the next step if the real-size profile shows wait gaps; on the synthetic model the wait is mostly hidden behind the mixer (cb B).
2. **Layer events on Metal measure host issue time, not compute.** The exception is the MoE layer event, which includes the routing wait, i.e. the time for the GPU to drain cb A. Per-class GPU time comes from kernel events (`clock: gpu`). DIAGNOSTIC_SUMMARY §6 (per-layer) is therefore not comparable across backends; §7 is.
3. **Kernel timing costs ~2.9 ms/step on the synthetic model** (one encoder per op). It is on only with `--log-level debug` plus kernel events. At real size the relative cost is far smaller, but it is not zero.
4. **GPU ramp after idle.** The first op after each host wait shows up to ~0.3 ms in timing mode (the max column), and Metal decode p95 is ~5 ms against a 3.5 ms p50 with events off. This is GPU clock ramp-down while the host routes. A real-size step keeps the GPU busier, so the effect should shrink. It is not measured on real weights.
5. **Prefill chunks with more than 64 distinct experts per layer** wait between expert batches, so the arena can reuse the slots. The synthetic model (16 experts) never hits this. Real prefill (512 experts, top-10, 64-token chunks: a few hundred distinct experts per layer) will, in several batches per layer.
6. **The conditioned e2e witness is fragile by construction.** Any change in a bf16-rounded quantity, at even 1 ulp, can move it by ~1e-2. If a future kernel change breaks it, run the hybrid-mask bisection again. The scratch tool `build/attrib_test` is not committed; the recipe is to subclass the Metal backend and route a masked subset of glue ops to `Backend::` defaults.
7. **`ffn_act` is not bitwise** (`tanh`). It never was for the expert path either.
8. **CPU numbers include no glue speedup.** The CPU still runs the same reference code. The new virtual-call layer costs nothing measurable (A/B: 4.94 versus 4.95 ms).

## Files

| file | change |
|---|---|
| `src/core/backend.hpp` | deferred contract, tickets, `BatchStats`, device timing, glue-op virtuals |
| `src/core/backend_cpu.cpp` | CPU defaults (the old host loops, unchanged order) |
| `src/core/backend_metal.mm` | deferred encoder and command buffers, regions/consts/staging, per-op GPU timestamps, glue ops, batched experts |
| `kernels/backend/glue_kernels.metal` | new: glue kernels with double-float reductions |
| `kernels/mxfp4/mxfp4_kernels.metal` | `mxfp4_matvec_f32_batched` |
| `src/core/page_arena.hpp` | new: registered activation / load-time arenas |
| `src/core/model.{hpp,cpp}` | workspace forward, MoE issue/finish pipeline, pins, sync points, MTP on the workspace, attribution hooks |
| `src/core/arena.{hpp,cpp}` | `pinned_slots()` |
| `src/diag/tracer.{hpp,cpp}`, `src/diag/log.hpp`, `src/main.cpp` | GPU-clock kernel events, forwarding of the new backend API |
| `tests/test_metal_equiv.cpp`, `tests/test_diag.py` | tests above |
| `tools/metal_rt_probe.mm` | round-trip probe (§1) |
