# MXFP4 dequant matvec — report

Branch `mxfp4-kernel`. Deliverables under `kernels/mxfp4/`:

| File | What |
|---|---|
| `mxfp4_ref.py` | numpy reference: E2M1/E8M0 tables, nibble pack/unpack (2 orders), random MXFP4 generator, dequant, matvec (fp32 or fp64 accumulate), bf16 rounding, OCP-style quantizer, hand-checked block + selftest |
| `mxfp4_kernels.metal` | `mxfp4_matvec_f32` / `mxfp4_matvec_bf16`: dequant-on-the-fly matvec y = x @ Wᵀ |
| `harness/mxfp4_harness.mm` | Objective-C++ Metal harness (raw buffers in, y + timing JSON out) |
| `Makefile` | `make` (harness), `make metallib` (offline compile), `make test` |
| `test_mxfp4.py` | Metal vs numpy comparison + timing |

All tests use **synthetic numpy tensors only** (largest: 1.5 MB packed weights).
I did not open, mmap or read any checkpoint or `weights/` file.

## Environment notes

- **No numpy on the host.** I created a worktree-local venv (`.venv/`, gitignored)
  with `pip install --no-cache-dir numpy` (numpy 2.5.5, Python 3.15.2). `make test`
  uses it automatically.
- **The Metal Toolchain is not installed.** `xcrun -sdk macosx metal` fails with
  `cannot execute tool 'metal' due to missing Metal Toolchain`. Installing it
  (`xcodebuild -downloadComponent MetalToolchain`) writes outside the worktree,
  so I didn't. Instead:
  - `make metallib` keeps the offline `xcrun -sdk macosx metal` → `metallib` path.
    `test_mxfp4.py` tries it first and uses the `.metallib` when it builds.
  - When the offline compile isn't available, the harness compiles the same
    `.metal` source at runtime with `MTLDevice newLibraryWithSource:`, using
    `MTLMathModeSafe` so NaN scales keep IEEE behaviour. All results below come
    from this runtime-source path. **The offline-compiled path has not been run.**
    Run `make test` after installing the toolchain to cover it.
- pyobjc isn't installed, so the harness is a standalone `.mm` built with clang++.

## Format decisions

Semantics: `W[n,k] = e2m1(nibble[n,k]) * 2^(scale[n, k/32] - 127)`, with
`y[n] = Σ_k W[n,k]·x[k]`.

The citations below follow OCP *Microscaling Formats (MX) Specification v1.0*
(Sept 2023):
- §5 / §5.1, Table 1: MXFP4 is k = 32 elements of FP4 E2M1 sharing one E8M0
  scale X. Each element decodes as `v_i = X · P_i`. If X is NaN, every v_i is NaN.
- §5.3.3: FP4 E2M1 element format.
- §5.4.1: E8M0 scale format.
- §6.3: conversion/quantization. Only the optional `quantize_mxfp4` uses this.

I wrote these section numbers from memory of the v1.0 PDF and did not re-check
them against the document in this session. Confirm them before relying on them.

**Layout.** The released shapes match this reading:
- packed `uint8 [N, K/2]`, two nibbles per byte, along the contiguous (input) dimension
- scales `uint8 [N, K/32]`, one byte for each 32 consecutive elements of a row

Checks against the shapes:
- w1 `[4096, 384]` U8 holds 4096 × 768 fp4 values. Its scale `[4096, 24]` gives 768/32 = 24.
- w2 `[768, 2048]` U8 holds 768 × 4096 fp4 values. Its scale `[768, 128]` gives 4096/32 = 128.

Nothing in the shapes contradicts the task's description.

**Nibble order. This is the main open question.** The spec doesn't define packing,
and I was not allowed to inspect the checkpoint. Both orders are implemented:
- **Default, interleaved:** byte b holds element 2b in the low nibble and element
  2b+1 in the high nibble. This is the convention of HF/gpt-oss MXFP4 and torchao.
- **`-DMXFP4_SPLIT_HALF=1`:** within each 32-block, byte j holds element j in the
  low nibble and element j+16 in the high nibble. This is llama.cpp's
  `block_mxfp4` order.

Both orders pass the exact and random tests. A negative-control test shows the
suite detects the wrong order (error ≈ 1.06). Confirm the real order with the CUDA
reference or the llama.cpp oracle on one expert before integration.

### E2M1 table implemented (code bits: s | e1 e0 | m, exponent bias 1)

| code | bits | value | code | bits | value |
|---|---|---|---|---|---|
| 0x0 | 0 00 0 | 0.0 | 0x8 | 1 00 0 | -0.0 |
| 0x1 | 0 00 1 | 0.5 (subnormal) | 0x9 | 1 00 1 | -0.5 |
| 0x2 | 0 01 0 | 1.0 | 0xA | 1 01 0 | -1.0 |
| 0x3 | 0 01 1 | 1.5 | 0xB | 1 01 1 | -1.5 |
| 0x4 | 0 10 0 | 2.0 | 0xC | 1 10 0 | -2.0 |
| 0x5 | 0 10 1 | 3.0 | 0xD | 1 10 1 | -3.0 |
| 0x6 | 0 11 0 | 4.0 | 0xE | 1 11 0 | -4.0 |
| 0x7 | 0 11 1 | 6.0 | 0xF | 1 11 1 | -6.0 |

The kernel uses a 16-entry `constant float` LUT, indexed by a shift-and-mask of
the packed uint32 word. The reference checks the LUT bit-for-bit against a decode
built from the bit fields (`e2m1_decode_bits`).

### E8M0 (ue8m0) table implemented

| byte s | value | how the kernel builds it |
|---|---|---|
| 0x00 | 2^-127 (fp32 subnormal) | bit pattern `0x00400000` (GPU math may flush it to 0) |
| 0x01 … 0xFE | 2^(s-127), e.g. 0x7C → 0.125, 0x7F → 1, 0x80 → 2 | `as_type<float>(s << 23)`, exact |
| 0xFF | NaN | explicit check |

The product `e2m1 · 2^(s-127)` is exact in fp32 for s in 1…254, so dequant is
lossless. Accumulation is fp32.

### Hand-computed block (exact-match case)

The case has K = 32 and `x[i] = i`.
- Elements 0..15 use codes 0x0..0xF, values `[0,.5,1,1.5,2,3,4,6,-0,-.5,-1,-1.5,-2,-3,-4,-6]`.
- Elements 16..31 alternate between code 0x7 (6.0, even index) and code 0x0 (odd index).
- Packed interleaved, the bytes are `10 32 54 76 98 BA DC FE 07 07 07 07 07 07 07 07`.

Dot product:
- Σ_{i<16} v_i·i = 96 − 240 = −144
- Σ_{i≥16} = 6·(16+18+…+30) = 1104
- Block dot = 960

Expected outputs by scale:

| row | scale byte | multiplier | expected y |
|---|---|---|---|
| 0 | 128 | ×2 | 1920 |
| 1 | 124 | ×1/8 | 120 |
| 2 | 127 | ×1 | 960 |
| 3 | 255 | NaN | NaN |

The case is asymmetric on purpose, so swapping the nibble order changes the
answer: with high/low swapped, row 0 would be 2016.

## Kernel design (v1, readable)

- One SIMD-group (32 lanes) per output row, and S SIMD-groups (rows) per
  threadgroup. S is set by the host; tested values are 1, 2, 4 and 8.
- Each lane loads one `uint32` word per step. A word is 8 fp4 values, a quarter
  of a block. The 32 lanes together read 128 contiguous bytes of the row, so the
  loads are coalesced.
- Each lane looks up its block's E8M0 scale (`scales[row, wi/4]`) and accumulates
  `scale · Σ e2m1(nibble)·x`. A `simd_sum` reduction produces y[row].
- Activations can be `float` or `bfloat` (MSL `bfloat`), as two template
  instantiations. Output is fp32.
- Requirements: K % 32 == 0, and a 4-byte-aligned weight buffer. The converter's
  64 B offsets satisfy this.

## Test output (verbatim, `.venv/bin/python kernels/mxfp4/test_mxfp4.py`)

```
offline compile (xcrun -sdk macosx metal): UNAVAILABLE -> error: error: cannot execute tool 'metal' due to missing Metal Toolchain; use: xcodebuild -downloadComponent MetalToolchain
  falling back to runtime compile of mxfp4_kernels.metal (newLibraryWithSource)
[PASS] hand 32-elem block exact (f32 x): metal=[1920.0, 120.0, 960.0, nan] ref=[1920.0, 120.0, 960.0, nan] hand=[1920.0, 120.0, 960.0, nan]
[PASS] hand 32-elem block exact (bf16 x): metal=[1920.0, 120.0, 960.0, nan] ref=[1920.0, 120.0, 960.0, nan] hand=[1920.0, 120.0, 960.0, nan]
[PASS] hand 32-elem block exact (split-half order): metal=[1920.0, 120.0, 960.0, nan]
[PASS] negative control (wrong nibble order is detected): max|dy|/max|y|=1.06e+00 (must exceed 0.02)
[PASS] random W[4096,768] f32 x, interleaved, rows/tg=4: rel_err vs fp32-acc: max|dy|/max|y|=1.20e-07 elementwise=4.70e-05; vs fp64: 1.20e-07
[PASS] random W[4096,768] bf16 x, interleaved, rows/tg=4: rel_err vs fp32-acc: max|dy|/max|y|=1.34e-07 elementwise=3.35e-05; vs fp64: 6.71e-08
[PASS] random W[768,4096] f32 x, interleaved, rows/tg=4: rel_err vs fp32-acc: max|dy|/max|y|=1.58e-07 elementwise=1.08e-05; vs fp64: 9.89e-08
[PASS] random W[768,4096] bf16 x, interleaved, rows/tg=4: rel_err vs fp32-acc: max|dy|/max|y|=1.20e-07 elementwise=2.40e-05; vs fp64: 1.20e-07
[PASS] random W[37,96] f32 x, interleaved, rows/tg=4: rel_err vs fp32-acc: max|dy|/max|y|=6.77e-08 elementwise=8.96e-07; vs fp64: 6.77e-08
[PASS] random W[37,96] f32 x, interleaved, rows/tg=1: rel_err vs fp32-acc: max|dy|/max|y|=2.38e-07 elementwise=5.83e-07; vs fp64: 1.19e-07
[PASS] random W[768,4096] f32 x, split_half, rows/tg=4: rel_err vs fp32-acc: max|dy|/max|y|=1.56e-07 elementwise=8.29e-05; vs fp64: 1.56e-07
[PASS] random W[4096,768] f32 x, interleaved, rows/tg=1: rel_err vs fp32-acc: max|dy|/max|y|=1.11e-07 elementwise=6.24e-05; vs fp64: 1.11e-07
[PASS] random W[4096,768] f32 x, interleaved, rows/tg=2: rel_err vs fp32-acc: max|dy|/max|y|=1.03e-07 elementwise=3.12e-05; vs fp64: 9.99e-08
[PASS] random W[4096,768] f32 x, interleaved, rows/tg=8: rel_err vs fp32-acc: max|dy|/max|y|=1.12e-07 elementwise=4.91e-05; vs fp64: 5.62e-08

Timings (GPU time from MTLCommandBuffer GPUStart/EndTime; synthetic data, weights fit in SLC so this is cache-warm):
  kernel                 N     K rows/tg  cb median us  cb min us  batched avg us  batched GB/s
  mxfp4_matvec_f32    4096   768       4          9.25       7.54            5.63         300.1
  mxfp4_matvec_bf16   4096   768       4          6.83       6.08            4.87         346.8
  mxfp4_matvec_f32     768  4096       4         10.50      10.12            6.82         247.8
  mxfp4_matvec_bf16    768  4096       4          9.71       9.46            6.19         271.8
  mxfp4_matvec_f32    4096   768       1          7.00       6.75            5.16         327.4
  mxfp4_matvec_f32    4096   768       2          7.00       6.62            5.21         324.7
  mxfp4_matvec_f32    4096   768       8          6.88       6.62            5.18         326.2
  device: Apple M5 Max, compile: runtime-source

14/14 checks passed
```

The random-pack tolerance is max rel err < 2e-2 against the fp32-accumulate
reference. The test checks two metrics:
- `max|dy| / max|y|`
- elementwise `|dy| / max(|y|, 1e-3·max|y|)`

Observed error is about 1e-7, which is fp32 rounding-order noise, because dequant
is exact. Random scales are drawn from 2^-10..2^4. Every row is also
poison-checked: y starts as NaN, so a row the kernel never wrote shows up as NaN.

## Measured kernel time (Apple M5 Max, synthetic data)

- **w1 shape `[4096, 768]`** (1.5 MB fp4 + 96 KB scales): about 4.9–5.6 µs per
  matvec with back-to-back dispatches. That is 300–350 GB/s effective, and bf16
  x runs slightly faster than fp32 x.
- **w2 shape `[768, 4096]`**: about 6.2–6.8 µs (250–270 GB/s). Only 768 rows means
  only 768 SIMD-groups, which isn't enough parallel work to fill the GPU.
- **Isolated dispatch:** with one dispatch per command buffer, a single matvec
  takes about 6–10 µs of GPU time.
- **Rows per threadgroup (1, 2, 4, 8)** makes no measurable difference at this shape.
- **Caveat:** these numbers are **cache-warm**. The same 1.5 MB buffer is reused,
  so it sits in the SLC. Cold expert weights streamed from DRAM or NVMe will be
  bandwidth-bound differently. Treat the numbers as a compute-path baseline, not
  end-to-end expert throughput.

## Known gaps / next steps

1. **Unconfirmed nibble order and layout.** Both orders are implemented, but I
   couldn't check which one the checkpoint uses. Validate against the CUDA
   reference or llama.cpp on one real expert.
2. **No swizzle / repack.** Weights are read in checkpoint row-major order.
   Interleaving scales with their data, or repacking per tile for wider
   (uint4 / 16 B) loads, is future work.
3. **One row per SIMD-group.** Lanes are under-used at K = 768: 96 words over
   32 lanes is 3 words each. Candidates:
   - several rows per SIMD-group
   - a 16 B load per lane
   - keeping x in threadgroup memory
   - for w2 (N = 768), split-K across SIMD-groups to get more parallelism
4. **No fused expert path yet.** Still to do:
   - batched/fused multi-expert dispatch (10 routed experts + 1 shared, indexed by router output)
   - fp8_e4m3 activations, which the README lists as the activation format
   - matmul for prefill and the MTP draft batch
5. **E2M1 decode uses a constant-memory LUT.** A faster option builds the fp16
   bit pattern directly, `as_type<half>(((n&7)<<9)|((n&8)<<12)) * 2^14`, folding
   the 2^14 into the scale. It's left out because it depends on fp16 subnormals.
6. **s = 0x00 scale (2^-127).** It is a subnormal and may flush to 0 on the GPU.
   The test doesn't cover it; real weights shouldn't contain it.
7. **The offline `.metallib` path is untested** because the Metal Toolchain is
   missing (see Environment notes).
8. **Timing is cache-warm and single-kernel.** There's no DRAM-cold or
   streamed-from-NVMe measurement yet.
9. **Spec section numbers** in the comments are from memory. Verify them against
   the OCP MX v1.0 PDF.
