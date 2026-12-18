# MTLIndirectCommandBuffer (compute ICB) feasibility + encode-cost probe — nemo-engine

- Date: 2026-12-18. Host: Apple M5 Max, macOS 27.2.1 (26B131), Xcode SDK macOS 27.3, `Apple clang 21.0.0`.
- Scope: read-only analysis of `~/nemo-engine`; probe code/notes under `/Users/razvan-constantinbotezatu/.hermes/cache/scratch/icb-probe/`.
- Probe: `icb_probe.mm` (build: `clang++ -std=c++17 -fobjc-arc -O2 -framework Foundation -framework Metal icb_probe.mm -o icb_probe`), logs `run1.txt`, `run2.txt`, `run3.txt`.

## TL;DR

- **API works on macOS 27 / M5 Max**: compute ICBs (`MTLIndirectCommandTypeConcurrentDispatch`) exist, can hold 845 commands, and command arguments can be updated in place with `setKernelBuffer` on an already-encoded `MTLIndirectComputeCommand` (empirically verified; barrier flag preserved). **`setBytes` does not exist** on `MTLIndirectComputeCommand` — per-call param structs must live in a bound buffer.
- **Measured CPU encode cost is tiny**: 845 dispatches with 2–6 buffer bindings + 32 B params cost **127–161 µs** plain (0.15–0.19 µs/dispatch). ICB execute-only costs **3–5 µs** host; ICB with in-place argument updates costs **28–32 µs** host+commit (0.033–0.038 µs/dispatch). **Delta: 100–131 µs/step**, i.e. **0.12–0.16 µs/dispatch saved (≈78–80% of raw Metal encode)**.
- **But that is only 3.7–4.8 % of the ~2.7 ms non-kernel budget** (0.28–0.36 % of the 35.9 ms step) — and the probe shows a **GPU-side tax**: ICB with per-command `setBarrier` made the synthetic 845-dispatch chain *slower* end-to-end than a plain serial encoder (+247–297 µs GPU wait; net total +163–206 µs) because ICB compute commands are concurrent by design. No GPU dispatch-gap reduction was observed.
- **Recommendation: NO-GO for dedicated ICB work on the dense chain now.** The 2.7 ms residual is dominated by CPU↔GPU syncs (28 MoE layers each do `submit()` + `sync_to()` per step), CPU router selection, and (in the diagnostic run) per-op encoder switching from op-timing — none of which ICB touches. Revisit only as a free rider on a larger schedule-replay refactor or if an unprofiled profile shows raw encode >0.5 ms/step.

---

## 1. API facts (macOS 27 SDK headers + Apple docs)

Header root: `$(xcrun --show-sdk-path)/System/Library/Frameworks/Metal.framework/Headers/` (`/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/Metal.framework/Headers/`).

### 1.1 Availability, command types, limits

| Fact | Evidence |
|---|---|
| `MTLIndirectCommandBuffer` protocol is macOS 10.14+, but **compute** commands/`indirectComputeCommandAtIndex:` are **macOS 11.0+** (iOS 13, Mac Catalyst 14). | `MTLIndirectCommandBuffer.h:171-187` (`indirectComputeCommandAtIndex:` at L185, `API_AVAILABLE(macos(11.0), macCatalyst(14.0), ios(13.0))`) |
| Compute ICB command types: **`MTLIndirectCommandTypeConcurrentDispatch` (1<<5)** for `concurrentDispatchThreadgroups:threadsPerThreadgroup:` and `MTLIndirectCommandTypeConcurrentDispatchThreads` (1<<6) for `concurrentDispatchThreads:`. **There is no “serial” compute ICB command type.** Render and compute commands cannot be mixed; `commandTypes` header comment says “MTLCommandTypeDispatch cannot be mixed with any other command type.” | `MTLIndirectCommandBuffer.h:19-30` (L25, L27), L56-61; docs `.../mtlindirectcommandbufferdescriptor/commandtypes` (“You can't combine rendering and compute commands in the same indirect command buffer”) |
| Creation: `newIndirectCommandBufferWithDescriptor:maxCommandCount:options:` (macOS 10.14+). `maxCommandCount` reserves per-command space; `.size` reports capacity; `resetWithRange:` resets slots. | `MTLDevice.h:988-996`; `MTLIndirectCommandBuffer.h:174,182`; docs `.../mtlindirectcommandbuffer` |
| **Range limit**: execution range length is documented as ≤ **16,384** commands. Probe: creation with `maxCommandCount` 16,384 **and** 16,385 both returned non-nil on macOS 27.2.1 (`size=16384` for the first); 845 is far below and safe. | Apple docs “The maximum length of the range is 16384 commands” (also Apple forum thread 704447); probe `run1.txt` line 4 |
| Storage: ICB is an `MTLResource`; probe created with `MTLResourceStorageModeShared` and it works. | `MTLIndirectCommandBuffer.h:172`; probe `icb_probe.mm` |

### 1.2 Descriptor

| Property | Meaning / constraint | Evidence |
|---|---|---|
| `commandTypes` | Set to `MTLIndirectCommandTypeConcurrentDispatch` for our dispatch-threadgroups kernels. Determinant of per-command memory footprint (set only what you use). | `MTLIndirectCommandBuffer.h:59-61`; docs `.../commandtypes` |
| `inheritPipelineState` | Default **NO**. If NO: encode `setComputePipelineState:` per command (command ignores parent encoder PSO). If YES: do **not** set PSO per command; commands inherit the PSO from the parent encoder (so one ICB can only run one kernel — not suitable for 845 mixed kernels). | `MTLIndirectCommandBuffer.h:67`; docs `.../inheritpipelinestate` |
| `inheritBuffers` | **Always set explicitly.** If NO: bind buffers per command (`setKernelBuffer:offset:atIndex:`); if YES: commands inherit the parent encoder's buffer table and you must not call `setKernelBuffer`. For nemo (different weights/activations per dispatch) must be **NO**. | `MTLIndirectCommandBuffer.h:73`; docs `.../inheritbuffers` |
| `maxKernelBufferBindCount` | macOS 11+. “The maximum number of buffers that you can set per command for the compute kernel.” Metal reserves memory per command; ignored if `inheritBuffers = YES`. Must be ≥ (highest buffer index used + 1): in probe 2 buffers + params at index 2 → 3; 6 buffers + params at index 6 → 7. nemo max is 8 (gdp recurrence binds 7 buffers + params, `backend_metal.mm:341`). | `MTLIndirectCommandBuffer.h:122`; docs `.../maxkernelbufferbindcount` |
| `maxKernelThreadgroupMemoryBindCount` | macOS 14+, default 31; only for dynamic threadgroup-memory bindings (static `threadgroup` arrays in MSL don't need it). | `MTLIndirectCommandBuffer.h:129` |
| `supportDynamicAttributeStride` | macOS 14+; only for `MTLBufferLayoutStrideDynamic` stride bindings; not needed. | `MTLIndirectCommandBuffer.h:163` |

### 1.3 MTLIndirectComputeCommand — what IS and ISN'T supported

Protocol `MTLIndirectComputeCommand` (`MTLIndirectCommandEncoder.h:78-113`, macOS 11+):

Supported:
- `setComputePipelineState:` (L80) — per-command PSO (when `inheritPipelineState = NO`).
- `setKernelBuffer:offset:atIndex:` (L82) — buffer argument table; `(buffer, offset, index)`.
- `concurrentDispatchThreadgroups:threadsPerThreadgroup:` (L97-98) — matches `dispatchThreadgroups` grids; this is our dispatch form.
- `concurrentDispatchThreads:threadsPerThreadgroup:` (L99-100) — arbitrary grids.
- `setBarrier` / `clearBarrier` (L102-104; **macOS 14+**, iOS 17+; header at L62-63) — per-command synchronization flag.
- `setThreadgroupMemoryLength:atIndex:` (L111), `setStageInRegion:` (L112), `setImageblockWidth:height:` (L106, compute imageblock), `reset` (L108).

**NOT supported / absent:**
- **No `setBytes:length:atIndex:`** — not in the protocol. Per-call `constant T& p [[buffer(n)]]` structs must be written into an `MTLBuffer` (or argument buffer) and bound with `setKernelBuffer:offset:atIndex:`. Apple doc for `setKernelBuffer` explicitly says: “If you need to pass other kinds of parameters to your shader, such as textures and samplers, create an argument buffer and pass it to the shader using this method.” (`.../mtlindirectcomputecommand/setkernelbuffer(_:offset:at:)`). This is fine for nemo (all params are small POD structs, 8–140 B), at the cost of a param buffer (or per-slot slice of one).
- No `setTexture:` / `setSampler:` / `setBuffer:offset:atIndex:` on the indirect protocol (nemo kernels use buffers only — no textures/samplers — so no blocker).
- Only **concurrent** dispatch semantics (see 1.4).

### 1.4 Concurrency / serialization (critical for nemo's dependent chain)

- Apple docs for `concurrentDispatchThreadgroups(_:threadsPerThreadgroup:)`: “Compute commands encoded into an indirect command buffer **don't automatically serialize access to resources** with other commands in the indirect command buffer. Use barriers to serialize access to resources within a range of commands. See `setBarrier()`.”
- `setBarrier()`: “Adds a barrier to ensure that commands executed **prior to this command are complete before this command executes**.” `clearBarrier()` “Removes any barrier set on the command.” Both macOS 14+ (`MTLIndirectCommandEncoder.h:62-63`). So for a 845-deep dependent chain, **every command after the first needs `setBarrier`**, i.e. effectively serial execution; `MTLIndirectCommandTypeConcurrentDispatch` is the only compute ICB dispatch type, so there is no way to ask for a serial ICB at the command level.
- Probe verification (`run1-3.txt`, `[TEST]` lines):
  - 2-command dependent chain (+1 then +10, barrier on 2nd) → value **11 PASS**.
  - Same chain after in-place buffer update without reset → **11 PASS** (barrier survives argument update).
  - 845-command dependent increment chain **with** barrier → **845 PASS**; **without** barrier → 620–652 (wrong) and ~4× faster GPU wait (~0.27–0.30 ms vs ~1.1 ms), proving the commands really execute concurrently and need explicit barriers.
- Note the barrier semantics: `setBarrier` on command *i* waits for all prior commands in the ICB; without it commands may overlap. There is no penalty-free “serial ICB”.

### 1.5 Pipeline-state requirement

- `MTLComputePipelineDescriptor.supportIndirectCommandBuffers` (macOS 11+, default **NO**; `MTLComputePipeline.h:70-73`) — “This flag makes this pipeline usable with indirect command buffers.” Read-only `MTLComputePipelineState.supportIndirectCommandBuffers` (L287-290).
- Probe on M5 Max / macOS 27.2.1: pipeline created via `newComputePipelineStateWithFunction:error:` reports `supportIndirectCommandBuffers = 0`; pipeline created via `MTLComputePipelineDescriptor` with `supportIndirectCommandBuffers = YES` reports **1** and works in an ICB.
- **Implication for nemo**: `load()` uses `[dev_ newComputePipelineStateWithFunction:fn error:&err]` (`backend_metal.mm:783`), so **all current PSOs are not ICB-capable**. Persisting ICB requires switching to the descriptor path (`computeFunction` + `supportIndirectCommandBuffers = YES`) for all 27 kernels and re-validating bitwise goldens.

### 1.6 Execution, hazards, completion

- Execution is via the compute encoder: `-executeCommandsInBuffer:withRange:` (macOS 11+, `MTLComputeCommandEncoder.h:297-301`) or the indirect-range variant using an `MTLIndirectCommandBufferExecutionRange` buffer (`:305-311`). Doc comment: “The same indirect command buffer may be executed any number of times within the same encoder.”
- **Hazards / `useResource:usage:`**: Headers and Apple sample require declaring resources accessed through the ICB on the encoder: `-useResource:usage:` (`MTLComputeCommandEncoder.h:263-269`) — “For tracked MTLResources, this method protects against data hazards. This method must be called before encoding any dispatch commands which may access the resource through an argument buffer.” The CPU ICB sample calls `useResource:usage:` for every buffer and for the ICB's data buffer; probe did the same (`useResource` on ICB, params, all buffers). With tracked, non-heap resources (nemo uses `newBufferWithBytesNoCopy` shared regions + shared scratch, no heaps), declaring each unique buffer once per encoder is enough; untracked resources would need fences.
- **Completion/wait**: ICB executes inside a normal `MTLCommandBuffer`; completion is the normal command-buffer lifecycle (`commit` / `waitUntilCompleted` / status / completion handler / shared event). No special ICB completion API.
- **Barrier caveat when mixing**: Apple's `MTLComputeCommandEncoder` overview states `executeCommandsInBuffer` “don't apply to any stage, which means you can't use a barrier to wait for all commands in an indirect command buffer to complete. However, each command within the MTLIndirectCommandBuffer applies to the same stages as when you encode the equivalent command directly.” So do not rely on `memoryBarrier` in the surrounding encoder to synchronize with an ICB; use separate encoders/command buffers (or fences/events), and rely on `setBarrier` inside the ICB.
- **Updating arguments**: Header/protocol has `setKernelBuffer` as a normal command method; the only doc statement about re-encoding is `MTLIndirectComputeCommand` overview: “Use this instance to reset or encode a command. You need to reset a command before encoding a new command.” The CPU ICB sample (render, 2018) says “you can't update an ICB's buffer set after you encode its commands” (it worked around by blitting into a fixed buffer). For **compute**, our probe on M5 Max/macOS 27 shows in-place `setKernelBuffer` on an already-encoded command **works** (results change correctly, barrier preserved); tinygrad and nanoattention-style engines also update bindings by `reset`+re-encode when bindings change, and only write params into a fixed parameter buffer when they change (no re-encode). Treat in-place binding updates as **empirically working but not explicitly guaranteed by Apple text**; the documented-safe equivalent for changing scalars is to write into the bound param buffer (allowed — buffer contents are read at execution), and for changing pointers you either (a) mutate via `setKernelBuffer` in place (probe PASS), or (b) `reset` + re-encode (probe: same cost as plain encode → no saving). Do not mutate an ICB while a command buffer that executes it is in flight.

### 1.7 Summary of what the probe confirmed on this machine

`run1.txt` / `run3.txt` (stable) and `run2.txt` (system-noise outlier):

```
device: Apple M5 Max
pipeline.supportIndirectCommandBuffers: newComputePipelineStateWithFunction=0, descriptor(flag YES)=1
ICB creation: maxCommandCount=16384 -> ok (size=16384), 16385 -> ok
[TEST] ICB initial encode -> yA = xA*2+1: PASS
[TEST] ICB in-place setKernelBuffer (no reset/re-encode) -> yB: PASS
[TEST] ICB 2-command chain, barrier on 2nd (+1 then +10): PASS (11)
[TEST] ICB in-place buffer update keeps barrier (-3 => +1/+10 => 11): PASS
CHAIN 845 x inc(64): plain serial       host=116-125 us wait=0.87-1.51 ms total=1.0-1.6 ms correct val=845
CHAIN 845 x inc(64): ICB + setBarrier   host=5.1-15.1 us wait=1.11-1.38 ms total=1.12-1.14 ms correct val=845
CHAIN 845 x inc(64): ICB NO barrier     host=3.9-5.6 us wait=0.26-0.30 ms correct=0 val=620-652
```

---

## 2. Measured encode cost (probe results)

Setup: one runtime-compiled library (MSL, `MTLMathModeSafe`), kernel `bench2` = 2 buffers + `constant Params& p [[buffer(2)]]` (32 B struct), `bench6` = 6 buffers + params at index 6; grid `(1,1,1)`, 64 threads/threadgroup (cost dominated by encode API calls, not grid size). Each timed rep creates one `MTLCommandBuffer`; plain path uses one `MTLDispatchTypeSerial` compute encoder (as `backend_metal.mm:681`) with `setComputePipelineState` + `setBuffer`×N + `setBytes:&params length:32 atIndex:N` + `dispatchThreadgroups` per dispatch × 845. ICB path: descriptor `commandTypes=ConcurrentDispatch`, `inheritPipelineState=NO`, `inheritBuffers=NO`, `maxKernelBufferBindCount=N+1`, `maxCommandCount=845`, `MTLResourceStorageModeShared`; per command `reset` + `setComputePipelineState` + `setKernelBuffer`×N + `setKernelBuffer` (param slot at `i*64` in a 54 KB shared buffer) + `setBarrier` (commands 1..844) + `concurrentDispatchThreadgroups`. ICB execute: `useResource` for ICB + 8 buffers + param buffer, then `executeCommandsInBuffer:withRange:NSMakeRange(0,845)`. Values below: **medians of 3 runs**, 25 timed reps each (after warm-up); component medians may not sum exactly due to rounding.

| path (845 dispatches) | bindings | host encode / update (µs) | µs/dispatch | commit (µs) | GPU wait (µs) | host+commit (µs) | total host→wait (µs) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Plain** (CB + serial encoder, setPipeline+setBuffer×N+setBytes+dispatch) | 2 + 32 B | **127.5** | **0.151** | 1.8 | 853.5 | **129.3** | 982.1 |
| **Plain** | 6 + 32 B | **161.0** | **0.191** | 2.0 | 920.3 | **163.0** | 1083.8 |
| **ICB execute-only** (pre-encoded, fixed args) | 2 + 32 B | 3.4 | 0.004 | 1.8 | 1100.5 | 5.2 | 1105.4 |
| **ICB execute-only** | 6 + 32 B | 3.3 | 0.0039 | 1.8 | 1217.5 | 5.1 | 1221.9 |
| **ICB in-place arg update** (`setKernelBuffer`×N per cmd + memcpy 32 B params + execute) | 2 + 32 B | 23.2 (update) + 2.7 (exec) | 0.033 (host total) | 1.8 | 1119.0 | **27.9** | 1145.1 |
| **ICB in-place arg update** | 6 + 32 B | 26.2 (update) + 3.2 (exec) | 0.038 (host total) | 2.2 | 1260.8 | **32.2** | 1290.0 |
| **ICB full re-encode** (reset+setPipeline+buffers+params+dispatch every call) | 2 + 32 B | 129.4 | 0.153 | 1.9 | 1105.7 | 131.3 | 1240.9 |
| **ICB full re-encode** | 6 + 32 B | 137.2 | 0.162 | 2.0 | 1248.5 | 139.2 | 1392.7 |

Derived deltas (per 845-dispatch step):

| comparison | 2-buffer | 6-buffer |
|---|---|---|
| Host encode saving (plain host+commit → ICB arg-update host+commit) | **101.4 µs** (129.3 → 27.9) = **0.120 µs/dispatch**, −78% | **130.8 µs** (163.0 → 32.2) = **0.155 µs/dispatch**, −80% |
| GPU wait change (ICB+barrier vs plain) | **+247 µs** (853.5 → 1100.5) | **+297 µs** (920.3 → 1217.5) |
| Total wall change (host→wait) | **+163 µs** (982.1 → 1145.1) | **+206 µs** (1083.8 → 1290.0) |
| Full re-encode vs plain host | +2 µs (no win) | −24 µs (noise; same work) |

Reading:
- **CPU side**: raw Metal encode is only **0.15–0.19 µs/dispatch** on this host; ICB collapses it to **~0.005 µs/dispatch execute-only** or **~0.031–0.038 µs/dispatch with full per-call argument updates**. Per-step saving is **0.10–0.13 ms**.
- **GPU side**: compute ICBs are concurrent commands, so a dependent chain needs `setBarrier` on 844 of 845 commands. In this synthetic trivial-kernel test that made GPU wait **~0.25–0.30 ms worse** than the plain serial encoder (consistent across runs 1–3: plain wait 0.80–0.85 ms vs ICB+barrier 1.08–1.12 ms for `bench2`; the 845×`inc` chain ICB+barrier was 1.11–1.38 ms vs plain 0.87–1.51 ms, noisy). **Net end-to-end on this synthetic: ICB is slower**, despite saving 0.10–0.13 ms of CPU. Real memory-bound kernels (30–150 µs each) may hide the barrier difference, but there is **no evidence of any GPU-side win**.
- **Full re-encode** (needed if kernel name/grid/PSO changes) costs exactly as much as plain encoding → **zero benefit** unless the ICB template is stable across calls.
- Binding cost scales weakly: 4 extra buffer bindings add ~34–37 µs per 845 plain encodes (~0.04 µs/dispatch per binding); ICB update adds ~3–4 µs per extra binding per 845.
- Variability: run 2 showed ~30 % higher host numbers across the board (plain 131.7/168.0 µs, ICB argupd 34.5/39.0 µs, ICB exec 9 µs; likely transient system load); medians above use the two clean runs + run 2; conclusions unchanged.

---

## 3. Fit for nemo-engine's dense chain

### 3.1 Current encode path (file:line refs, `src/core/backend_metal.mm`)

- `dispatch()` (`:790-802`) is the only place PSO/buffers/bytes/dispatch are issued: `setComputePipelineState` (`:796`), buffer table loop `setBuffer` (`:797-798`), `setBytes:params length:pbytes atIndex:i` (`:799`), `dispatchThreadgroups` (`:800`). Exactly the plain pattern measured above (plus a `pso_` hash-map lookup `:792-795` and `maxTotalThreadsPerThreadgroup` check `:794`).
- Per-op encoding goes through `Call::run` (`:647-656`): `@autoreleasepool` per op, `std::function<void(id<MTLComputeCommandEncoder>)>` invocation, `backs_` copy-back check, `flush()` if synchronous or staged output (`:652-655`). `Call::in/out/io` resolve raw pointers to `{MTLBuffer, offset}` via `std::map` region lookup `resolve_in` (`:624-645, :664-673`) or stage into a bump-allocated shared scratch buffer (`stage()` `:756-770`).
- Deferred mode: `set_deferred(true)` (`:216-219`); NemoModel calls it at `src/core/model.cpp:647`. `submit()` (`:222-232`) ends the encoder, commits one `MTLCommandBuffer`, appends an `Inflight` ticket. `wait(t)` (`:234-249`) `waitUntilCompleted` on tickets ≤ t; resets scratch only when nothing is in flight (`:245-248`).
- Encoder reuse: without op timing, **one** `MTLDispatchTypeSerial` compute encoder is reused for all ops in the open CB (`:677-683`). With op timing (diagnostics), each op gets a **fresh encoder** with start/end-of-encoder timestamps (`:685-698`, comment `:32-35`).
- Pipelines compiled via `newComputePipelineStateWithFunction:error:` (`:783`) → `supportIndirectCommandBuffers = NO` (see §1.5) — must change for ICB.
- Op dispatch shapes (how many Metal dispatches per backend op): `matmul` = 1 (`:303-305`); `gdp_mixer` = 6 (`:332-345`); `dsa_kv_append` 1 (`:358-360`); `dsa_indexer_k_append` 1 (`:372-374`); `dsa_indexer_topk` = 2 (`:393-397`); `dsa_sparse_mqa` 1 (`:411-413`); `experts` = 3 batched (`:491-497`), 3 grouped (`:471-477`), or 3×n_calls per-call fallback (`:502-511`); glue ops 1 each (`:525-527, 543-545, 555-557, 568-570, 579-581, 590-592, 604-606`).
- Kernel-name switches per call/regime (blocker for a single static ICB): `matmul` chooses among 10 kernels by dtype, `wide`, `n>1`/`tile_dense` (`:286-302`); `matmul_i8` wide `_t1/_t8`; `gdp_recurrence_f32_c{1,2,4}` by `DV` (`:326-331`); `dsa_indexer_scores_q{1,8}` by `n` (`:391-392`); experts batched vs grouped vs per-call vs waves (`:444-511`, model `expert_waves`).
- Params structs and arg counts (for ICB param buffer sizing): `DenseParams` 20 B (`:64`), `ReadNormParams` 80 B (`:84`, `kMaxS=16`), `WriteParams` 140 B (`:85`), `ScoreParams`/`MQAParams`/`RecParams` ≤ 32 B (`:68-74`). Max buffer args per dispatch: 7 + params = index 8 → `maxKernelBufferBindCount = 8` (`gdp_recurrence` at `:341`).

### 3.2 Dispatch mix and what is actually in the 2.7 ms

From `logs/20261218-025417/DIAGNOSTIC_SUMMARY.md` §7 (generate phase, per step = counts/63): **845 dispatches/step**: `matmul_bf16` 351 + `matmul_fp8` 104 + `matmul_i8` 1 = **456 dense matvec dispatches (54 %)**; `wide_read_norm` 101; `wide_write` 72; `experts` 28; `gdp_mixer` 32; `dsa_sparse_mqa` 8; `moe_combine` 28; `rmsnorm` 28; `layer_norm` 8; `dsa_indexer_topk` 8; `ffn_act` 32; `add` 28; `dsa_indexer_k_append` 8; `dsa_kv_append` 8. Step p50 35.86 ms, per-kernel GPU sum ≈33 ms, residual ≈2.7 ms.

Breakdown of the residual, and whether ICB touches it:

| component | estimate / evidence | ICB effect |
|---|---|---|
| Raw Metal encode of 845 dispatches (setPipeline/setBuffer/setBytes/dispatch) | **0.13–0.16 ms** measured (§2; engine also does 4–8 buffer bindings and map lookups) | **yes, removes ~0.10–0.13 ms** |
| Backend wrapper host work (Call/`std::function`/`resolve_in` std::map/`@autoreleasepool`/stage bump) | not measured; ~few hundred ns × a few hundred op calls ≈ 0.1–0.2 ms order | no, unless schedule is replayed at model level (L plan) |
| CPU↔GPU sync waits: every MoE layer does `moe_issue()` → `be_->submit()` then `moe_finish()` → `sync_to(ticket)` (`model.cpp:850-865`); 28 MoE layers/step (`moe` calls 1764/63=28, summary §6/7) → **28 submit+wait round trips per step**, plus waits at readout/step end | likely the dominant part of the residual (host waits while GPU drains, then GPU idles while CPU routes) | **no** |
| CPU router selection: `router::select_experts_f32` 512 experts × top-10 per token, for this layer + 2 lookahead layers (`model.cpp:860-890`); llamacpp ideas doc #6 estimates 0.2–0.5 ms host | ~0.2–0.5 ms | **no** (ICB doesn't move compute; GPU-routing idea #6 does) |
| GPU dispatch gaps / encoder switches | diagnostic run enabled kernel events → `TimedBackend` sets `set_op_timing(true)` (`src/diag/tracer.cpp:78-85`), so **each backend op gets its own encoder** (`backend_metal.mm:685-698`) — per-op encoder switches are inside the 33 ms GPU sum + 2.7 ms residual; “kernel events True” in summary §3. Unprofiled step has one encoder per CB | **no**; ICB also can't remove instrumentation encoders |
| Staging memcpy / scratch alloc (`Call::in/out`, `:756-770`) | small | no |

**Addressable share**: ICB can only target the first row (and maybe a slice of the second under an L-plan). Measured raw encode is **≤6 % of the 2.7 ms residual** (0.13–0.16 ms), and **0.28–0.36 % of the 35.9 ms step**.

### 3.3 Expected saving range for nemo

| scope | plain host encode (est./measured) | ICB host cost | saving/step | % of 2.7 ms residual | % of 35.9 ms step |
|---|---:|---:|---:|---:|---:|
| **Dense chain only** (456 matvecs, 4 buffer args + 20 B params) | 456 × ~0.17 µs ≈ **78 µs** | 456 × ~0.033 µs + ~5 µs ≈ **20 µs** | **~0.06 ms** | ~2.2 % | ~0.17 % |
| **All 845 dispatches**, 2-buffer-shaped (lower bound) | 127.5 µs | 28 µs | **~0.10 ms** | ~3.7 % | ~0.28 % |
| **All 845 dispatches**, 6-buffer-shaped (upper bound) | 161.0 µs | 32 µs | **~0.13 ms** | ~4.8 % | ~0.36 % |
| L-plan schedule replay (bypass per-op Call wrappers too) | adds ~0.05–0.15 ms speculative host wrapper savings | — | **~0.15–0.28 ms** (speculative) | ~6–10 % | ~0.4–0.8 % |

Best case tok/s: 35.9 ms → 35.8 ms = 27.6 → ~27.7 tok/s (+0.1). **Worst case**: if the +0.25–0.30 ms GPU barrier tax seen on synthetic trivial kernels carries over to the real chain, net is **−0.15 ms** (slower). Real kernels may hide it, but there is no measured GPU benefit to offset the risk.

### 3.4 Where ICB would/wouldn't fit mechanically for nemo

- **Stable across tokens (most of the 845)**: decode n=1 `DenseParams` are constant; weight/scale/activation offsets live in a handful of registered `MTLBuffer` regions (`register_region`, `:159-171`) and the `stage_buf_` bump allocator (`:756-770`) likely returns deterministic offsets each token because `wait()` resets `stage_used_` only when idle (`:245-248`) and decode repeats the identical op sequence. So a single ICB template *could* be encoded once per decode shape and executed every step, patching only param slots.
- **Changes per token**: KV append pointers (`dsa_kv_append` / `dsa_indexer_k_append` receive `k_rows`/`v_rows` offset by `pos`, `:348-374`; 16 dispatches/step) → in-place `setKernelBuffer` on those slots; `KVAppendParams.pos0` etc. → param memcpy; MoE expert spans from `arena_->fetch()` (`model.cpp:929-932`) → offsets into arena buffer vary per expert per token; `experts()` batched path (`:419-498`) also stages `MatvecCall`/`GroupTile` tables and picks kernel `mxfp4_matvec_f32_batched` vs `_grouped` vs per-call by shape/grouping (`:444-511`) — kernel name change forces reset+re-encode of those 3 dispatches (or a per-variant ICB).
- **Regime changes**: MTP verify / prefill (n>1) switch dense kernels from `dense_matvec_*` to `dense_matmul_*_t` (`:286-302`) and grid dims change (grid is baked into the ICB command, so even same-name different-n requires re-encode) → separate ICBs per regime/n or fallback to plain encode.
- **Params**: no `setBytes` → need a param buffer with per-command slots (size max 140 B → 256 B stride; 845 × 256 B ≈ 216 KB) bound at each kernel's param index; updating contents each token is a memcpy; updating bindings in place is the empirical path (§1.6).
- **Barriers**: every command after the first must call `setBarrier` (macOS 14+) because `ConcurrentDispatch` is the only compute ICB type; measured GPU tax on trivial dispatches +0.25–0.30 ms/845. Also `executeCommandsInBuffer` has no stage association → cannot barrier-wait for ICB completion from surrounding dispatches; mixing with direct dispatches in one encoder needs care (separate encoder/CB boundaries).
- **ICB in-flight mutation**: cannot rewrite commands/buffers while the GPU is executing them; decode's sync points usually drain, but MTP/draft/verify pipelines multiple CBs → double-buffer ICBs or gate on waits.

---

## 4. Blockers / risks

1. **No `setBytes`** on `MTLIndirectComputeCommand` (`MTLIndirectCommandEncoder.h:78-113`; docs list has no setBytes). Fix: param buffer with per-command slots, bound via `setKernelBuffer`. Sizes 16–140 B, max buffer index 8 → `maxKernelBufferBindCount = 8`. Not a blocker, just plumbing; adds ~216 KB shared buffer and per-slot memcpy.
2. **Pipelines not ICB-capable**: `backend_metal.mm:783` uses `newComputePipelineStateWithFunction:` → `supportIndirectCommandBuffers = 0` (probe). Must switch all kernels to `MTLComputePipelineDescriptor` + `supportIndirectCommandBuffers = YES` (`MTLComputePipeline.h:70-73`) and re-baseline bitwise goldens (same source, but pipeline variant changes).
3. **Concurrency/barrier requirement**: only `MTLIndirectCommandTypeConcurrentDispatch`/`ConcurrentDispatchThreads` exist (`MTLIndirectCommandBuffer.h:25-27`); commands don't auto-serialize (Apple docs); `setBarrier`/`clearBarrier` are macOS 14+ (`MTLIndirectCommandEncoder.h:62-63`). Probe: 845-chain without barriers gives wrong results (620–652 vs 845); with barriers correct but GPU wait +247–297 µs vs plain serial in synthetic. **Risk: GPU barrier tax could wipe out the 0.10–0.13 ms CPU saving.**
4. **Kernel-name / grid / n changes** require reset + full re-encode of affected commands, which probe showed costs the same as plain encode (129–137 µs per 845) → only stable regime (decode n=1) benefits; prefill/verify/MTP need separate ICBs or fallback. `matmul` has 10 kernel variants (`:286-302`); experts 3 variants (`:444-511`); gdp rec 3 (`:331`); indexer 2 (`:391-392`).
5. **In-place argument update is empirical, not explicitly documented**: probe PASS on M5 Max/macOS 27.2.1 (setKernelBuffer on encoded command, no reset; barrier preserved; results changed correctly), but `MTLIndirectComputeCommand` docs say “You need to reset a command before encoding a new command” and the CPU ICB sample says an ICB's buffer set can't be updated after encoding. Apple validation could tighten; safest documented pattern (reset/re-encode, or fixed bindings with only param-buffer contents changing) saves ~0 ms.
6. **Dynamic pointers**: MoE expert spans/offsets vary per token (`model.cpp:929-932`; `experts()` builds per-call bounds `:429-436`); KV append row pointers advance with `pos` (`:348-374`); scratch/stage offsets are only deterministic if op sequence and allocation order are invariant (likely for decode n=1, fragile under MTP/waves/schedule changes). Any mismatch must re-encode or fall back.
7. **Hazards / `useResource`**: Apple sample + header require `useResource:usage:` on the executing encoder for buffers accessed through an ICB (`MTLComputeCommandEncoder.h:263-269`). Nemo has ~few registered region buffers + stage buffer; declaring them adds host calls and a correctness obligation (missed resource = hazard; untracked buffers need fences).
8. **Mixed ICB/direct ordering**: `executeCommandsInBuffer` doesn't apply to a stage → no stage-barrier wait on ICB completion from surrounding dispatches (MTLComputeCommandEncoder docs). Engine currently interleaves ops in one serial encoder (`:677-683`); ICB integration should use separate encoders/CB boundaries or all-ICB ranges per CB.
9. **In-flight mutation**: cannot update an ICB while a CB executing it is in flight; MTP/draft multiple in-flight CBs require double-buffering or wait-gating.
10. **Size/limits**: 845 commands fine; docs cap execution range at 16,384 (creation 16,384 and 16,385 both succeeded here); descriptor `maxKernelBufferBindCount` up to 8; `maxCommandCount=845` allocation small. Not a blocker.
11. **No textures/samplers used by nemo kernels** (all buffer + threadgroup memory); if future kernels add textures, ICB needs argument buffers (doc: pass textures/samplers via argument buffer). Threadgroup memory static sizes don't need `setThreadgroupMemoryLength`.
12. **ROI / opportunity cost**: 0.10–0.13 ms of 35.9 ms (0.3–0.4 %). Other open ideas dwarf it: wide bf16 matvec 8–10 ms, wide fp8 matvec 5–6 ms (docs/research/llamacpp-ideas-decode.md #1/#2); GPU-side MoE routing 0.2–0.5 ms host + removes 28 CPU sync round trips (#6) directly attacks the 2.7 ms residual; also the diagnostic 35.9 ms was measured with kernel events on (per-op encoders, `tracer.cpp:78-85`), so unprofiled timing may already be faster.

---

## 5. Implementation plan

### S — optional spike (1–2 days): dense `matmul()` decode path only, behind a flag
- Create ICB-capable PSOs: keep `pso_` map but build via `MTLComputePipelineDescriptor` (`computeFunction=fn`, `supportIndirectCommandBuffers=YES`) instead of `:783`; verify `ps.supportIndirectCommandBuffers==1` and bitwise goldens.
- Add `opt_.icb` + an ICB template for the n=1 dense chain (456 matvecs, `matmul()` `:267-306`): descriptor `commandTypes=ConcurrentDispatch`, `inheritBuffers=NO`, `inheritPipelineState=NO`, `maxKernelBufferBindCount=5` (4 args + params index 4), `maxCommandCount=456`; one shared param buffer with 5×32 B? (DenseParams 20 B → 64 B stride); per command `reset`, `setComputePipelineState`, `setKernelBuffer`×4, `setKernelBuffer` params slot, `setBarrier` for i>0, `concurrentDispatchThreadgroups`.
- Per step: loop the 456 slots, in-place `setKernelBuffer`×4 with current `{w,sc,x,y}` offsets (or skip unchanged), memcpy `DenseParams` into slots, `useResource` once per unique buffer, `executeCommandsInBuffer:withRange:`; fallback to current path if kernel variant/shape differs from the recorded template (n≠1, wide/tiled/non-decode, different weight dtype layout).
- Measure real engine p50 with op timing **off** and **on**; kill criterion: host-side step time must drop by ≥0.05 ms and GPU wait must not regress by more than ~0.03 ms; otherwise abandon.
- Expected: ~0.06 ms/step (0.17 %), risk of barrier tax; likely stop here.

### M — full decode-chain ICB (1 week)
- Generalize S to all stable decode ops (dense, wide_read_norm/write, rmsnorm, layer_norm, gdp_mixer, dsa ops, experts batched): a backend-side "ICB plan" per schedule (op order, kernel, grid, tg, arg indices, param struct size/offset, barrier); record on first decode step, replay on subsequent steps with per-slot param memcpy + in-place arg updates where pointers changed; validate op count/order/kernel/shape/pointers each step; re-encode or fall back on any mismatch.
- Per-slot param arena (845 × 256 B); param index per slot; `maxKernelBufferBindCount` = max over ops (8).
- Per-regime ICBs: decode n=1 vs verify/prefill variants (dense_matmul_*_t; indexer q8; grouped experts); double-buffer ICBs for multi-inflight (MTP); separate encoder/CB boundaries around ICB execution to avoid mixed-ordering issues; declare all touched buffers with `useResource`.
- Add correctness harness: replay every decode step comparing outputs bitwise vs plain path across prompt lengths, MTP off/on, waves on/off.
- Expected: ≤0.10–0.13 ms/step (≈4–5 % of 2.7 ms), effort/risk high relative to payoff; only worth it if S shows zero regression and team wants the last 0.3 %.

### L — decode schedule replay (2–3 weeks, not recommended now)
- Model-level persistent command plan for the whole decode step (backend bypasses per-op `Call`/std::function/`resolve_in`; direct slot→buffer/offset table; param patch buffers; optional kernel fusion/reduction of dispatch count). This could remove raw encode (0.13–0.16 ms) plus wrapper overhead (~0.1–0.15 ms) = ~0.2–0.3 ms/step (~7–11 % of 2.7 ms, ~0.8 % of 35.9 ms), but requires reworking `NemoModel`/`MetalBackend` contract and all regime handling; still doesn't touch the 28 MoE syncs or router CPU time, which are the bigger residual components. Do only as part of a broader "remove MoE host syncs (GPU routing) + persistent schedule" effort, not for ICB itself.

---

## 6. Recommendation

**NO-GO for MTLIndirectCommandBuffer on nemo-engine's dense chain as a standalone optimization.**

- Measured raw encode cost is only **127–161 µs per 845 dispatches** (0.15–0.19 µs/dispatch); ICB cuts it to **28–32 µs** with in-place arg updates → **0.10–0.13 ms/step saved** (dense subset ~0.06 ms), i.e. **3.7–4.8 % of the 2.7 ms host+gap budget and 0.28–0.36 % of the 35.9 ms step** (~+0.1 tok/s at 27.6).
- The probe shows a **GPU-side barrier tax** (+0.25–0.30 ms wait on 845 trivial dependent dispatches, making end-to-end synthetic slower) because compute ICBs are concurrent-only and need `setBarrier` per command; plus pipeline recompile (`supportIndirectCommandBuffers=NO` today), no `setBytes` (param buffer per slot), and undocumented in-place binding updates.
- The 2.7 ms residual is dominated by 28 MoE `submit()`+`sync_to()` round trips per step (`model.cpp:850-865`), CPU router selection (`:860-890`), and per-op encoder switches when kernel events/diagnostics are on (`tracer.cpp:78-85`, `backend_metal.mm:685-698`) — ICB touches none of these.
- Spend effort on ideas #1/#2 (wide bf16/fp8 matvec, 8–10 + 5–6 ms) and #6 (GPU-side MoE routing / fewer host syncs, direct hit on the 2.7 ms); optionally re-profile without op timing to see the true unprofiled residual before considering any ICB work. Revisit ICB only as a low-cost rider on an L-plan schedule-replay refactor, or if a future unprofiled profile shows raw encode >0.5 ms/step.

---

## Appendix: artifacts and citations

Artifacts (all under `/Users/razvan-constantinbotezatu/.hermes/cache/scratch/`):
- `icb-probe/icb_probe.mm` — standalone ObjC++ probe (source shown above; includes correctness tests + benchmarks).
- `icb-probe/icb_probe` — built binary; build command in §TL;DR.
- `icb-probe/run1.txt`, `run2.txt`, `run3.txt` — raw probe output (3 runs × 25 reps medians).
- `icb-report.md` — this report.

SDK headers (`.../MacOSX.sdk/System/Library/Frameworks/Metal.framework/Headers/`):
- `MTLIndirectCommandBuffer.h:19-30` (types), `:56-61` (commandTypes comment “MTLCommandTypeDispatch cannot be mixed…”), `:67` inheritPipelineState, `:73` inheritBuffers, `:122` maxKernelBufferBindCount, `:129` maxKernelThreadgroupMemoryBindCount, `:174` size, `:182` resetWithRange, `:185` indirectComputeCommandAtIndex (macOS 11).
- `MTLIndirectCommandEncoder.h:62-63` setBarrier/clearBarrier (macOS 14), `:78-113` MTLIndirectComputeCommand (L80 setComputePipelineState, L82 setKernelBuffer, L97 concurrentDispatchThreadgroups, L99 concurrentDispatchThreads, L102/104 barrier, L108 reset, L111 setThreadgroupMemoryLength; no setBytes).
- `MTLComputeCommandEncoder.h:263-269` useResource:usage:, `:297-301` executeCommandsInBuffer:withRange: (macOS 11), `:305-311` indirect-range variant.
- `MTLComputePipeline.h:70-73` MTLComputePipelineDescriptor.supportIndirectCommandBuffers (macOS 11), `:287-290` MTLComputePipelineState.supportIndirectCommandBuffers.
- `MTLDevice.h:988-996` newIndirectCommandBufferWithDescriptor:maxCommandCount:options:.

Apple docs:
- https://developer.apple.com/documentation/metal/mtlindirectcommandbuffer
- https://developer.apple.com/documentation/metal/creating-an-indirect-command-buffer
- https://developer.apple.com/documentation/metal/encoding-indirect-command-buffers-on-the-cpu
- https://developer.apple.com/documentation/metal/mtlindirectcommandbufferdescriptor/commandtypes
- https://developer.apple.com/documentation/metal/mtlindirectcommandbufferdescriptor/inheritpipelinestate
- https://developer.apple.com/documentation/metal/mtlindirectcommandbufferdescriptor/inheritbuffers
- https://developer.apple.com/documentation/metal/mtlindirectcommandbufferdescriptor/maxkernelbufferbindcount
- https://developer.apple.com/documentation/metal/mtlindirectcomputecommand
- https://developer.apple.com/documentation/metal/mtlindirectcomputecommand/concurrentdispatchthreadgroups(_:threadsperthreadgroup:)
- https://developer.apple.com/documentation/metal/mtlindirectcomputecommand/setbarrier()
- https://developer.apple.com/documentation/metal/mtlindirectcomputecommand/setkernelbuffer(_:offset:at:)
- https://developer.apple.com/documentation/metal/mtlcomputepipelinedescriptor/supportindirectcommandbuffers
- https://developer.apple.com/documentation/metal/mtlcomputecommandencoder (executeInBuffer has no stage / barrier note)
- Apple Developer Forums thread 704447 (“The maximum length of the range is 16384 commands”).

nemo-engine references (read-only):
- `src/core/backend_metal.mm:64,84-85` param structs; `:159-171` register_region; `:222-232` submit; `:234-249` wait; `:267-306` matmul; `:303-305` dense c.run; `:332-345` gdp_mixer 6 dispatches; `:348-397` dsa ops; `:419-511` experts (3 variants); `:525-606` glue; `:647-656` Call::run; `:664-673` resolve_in; `:677-703` encoder/end_encoder; `:685-698` per-op timing encoder; `:756-770` stage; `:772-788` load (L783 newComputePipelineStateWithFunction); `:790-802` dispatch helper.
- `src/core/model.cpp:647` set_deferred; `:850-858` moe_issue submit; `:860-890` moe_finish sync_to + CPU router + lookahead; `:1168-1175` per-layer submit/moe_finish.
- `src/diag/tracer.cpp:78-85` TimedBackend enables set_op_timing(true) when kernel events enabled.
- `logs/20261218-025417/DIAGNOSTIC_SUMMARY.md` §3 kernel events True, §6/§7 per-kernel counts (845 dispatches/step, 28 MoE layers/step, p50 35.86 ms).
- `docs/research/llamacpp-ideas-decode.md` step budget and ideas #1/#2/#6.
