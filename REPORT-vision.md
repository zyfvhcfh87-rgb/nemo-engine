# REPORT: vision encoder (issue #5)

Branch `vision`, on top of `396a93b`. **No real weights were opened or run.** Every test here uses synthetic tensors or synthetic mini-models written under `build/`. The real-weight smoke and parity runs are the parent's job (§8).

## Result

The checkpoint's Pixtral-style image tower now runs end to end on both backends. The pipeline:

- decode → RGB over white → cv2 INTER_CUBIC float resize → normalize → patchify;
- patch embedding → `ln_pre` → 30 pre-norm blocks with 2D RoPE and full bidirectional flash attention → `pre_mm_projector_norm` → 2×2 patch merger → GELU-tanh adapter;
- the result is `[Wt*Ht, 3072]` f32 embeddings in `[IMG]` order.

It is wired into the engine in two ways:

- **`nemo vision`**: the encoder alone. It writes raw f32 to a file and puts the grid/shape keys in its closing JSON line.
- **`nemo chat --image PATH`**: the image is attached to the first user message, and the encoder's rows replace the `[IMG]` token embeddings in prefill.

Text-only runs take the same code path and give bit-identical results. The tower is lazy: text-only runs bind, fault and register nothing, and `dense_live_ranges()` is unchanged for them.

All suites pass (§5). Every check runs on synthetic weights.

- Metal vs CPU, whole tower + adapter: rel-L2 ≤ 4.7e-5 on the mini model (tensor units), 6–8e-7 through the CLI.
- CPU tower vs an independent float64 natural-order oracle: max rel 3.3e-5.
- 12100-patch attention, Metal vs f64 spot rows: rel-L2 < 1e-5.

## 1. Files

| file | what |
|---|---|
| `src/core/image_io.hpp`, `image_io.cpp` | Preprocessing, pure C++: `rgba_over_white` + `pil_blend` (PIL paste), `resize_bicubic` (cv2 float INTER_CUBIC), `normalize_chw`, `patchify`, `preprocess_rgb` / `preprocess_rgba` |
| `src/core/image_io.mm` | `decode_file` (ImageIO/CoreGraphics; see §3.1) and `write_png_rgba` (test helper) |
| `src/core/vision.hpp`, `vision.cpp` | `VisionParams` (params.json `vision_encoder` + text `dim` / `norm_eps`), `VisionModel` (bind, prefault, attach/detach, encode) |
| `kernels/vision/vision_kernels.metal` | `vision_rope_pairs`, `vision_silu_mul`, `vision_gelu_tanh`, and `vision_attn_hd{8,16,32,64,128}` (flash attention) |
| `src/core/backend.hpp:269-273`, `backend_cpu.cpp`, `backend_metal.mm:947-1010` | New Backend ops `rope_pairs`, `attention`, `silu_mul`, `gelu_tanh` (CPU reference and Metal); `unregister_region` (`backend.hpp:155`, Metal `:228`) |
| `src/core/cpu_ops.hpp:180-187` | `ref::rope_pairs`, `ref::attention_row`, `ref::gelu_tanh` (the CPU reference math) |
| `src/core/model.hpp/.cpp` | `ModelParams::vision`; `forward(..., emb)`; `prefill(tokens, slot, emb)`; `encode_image` / `release_vision` / `vision_info` (lazy tower) |
| `src/diag/tracer.hpp/.cpp` | `TimedBackend` forwards the four ops (kernel events `rope_pairs`, `attention`, `silu_mul`, `gelu_tanh`) and `unregister_region` |
| `src/main.cpp` | `nemo vision`; `chat --image` |
| `tests/vision_oracle.hpp` | An independent float64 natural-order encoder (explicit `F.unfold` gather, unpermuted merging weight) |
| `tests/orch_synth.hpp` | `MiniDims::vis_*`, `write_vision()`: a synthetic tower using the checkpoint's tensor names and layouts. It is written after every text tensor, so the text model stays byte-identical |
| `tests/test_orchestrator.cpp`, `tests/test_metal_equiv.cpp`, `tests/test_diag.py`, `tests/diag_synth.cpp` | Tests (§5) |
| `tests/run_metal.sh`, `tests/run_orchestrator.sh`, `tests/diag.mk`, `tests/run_diag.sh` | Sources, frameworks and the synthetic vision model |

The root `Makefile` is untouched (§8).

## 2. Design

### 2.1 Encoder semantics (`vision.hpp` header; ref_pixtral.py / ref_model.py)

| step | computation | reference |
|---|---|---|
| patch embedding | `x = patches[N, 588] @ patch_conv[2048, 3·14·14]^T` (stride-14 conv, no bias == linear) | ref_pixtral.py VisionTransformer `patch_conv` |
| pre-norm | `RMSNorm(x, ln_pre, 1e-5)` | `ln_pre` |
| block × 30 | `x += wo(attn(rope(wq·xn), rope(wk·xn), wv·xn))` with `xn = RMSNorm(x, attention_norm, 1e-5)`; then `x += w2(silu(w1·xn) * w3·xn)` with `xn = RMSNorm(x, ffn_norm, 1e-5)` | TransformerBlock / Attention / FeedForward |
| 2D RoPE | `f_i = 1/θ^(2i/hd)` (float32 like torch). Pair `k < hd/4` rotates by `row·f_{2k}`, pair `hd/4+k` by `col·f_{2k+1}`. Consecutive (even, odd) pairs | precompute_freqs_cis_2d (ref_pixtral.py:964-1040) |
| attention | Full bidirectional, scale `1/√hd`, softmax f32, no mask / bias / softcap | Attention |
| pre-projector norm | `RMSNorm(y, pre_mm_projector_norm, params.norm_eps)`: the text eps | ref_model.py:1249-1252 |
| merger | `v[t][s²·d + j] = y[patch j of block t][d]` (`F.unfold` channel-major, `j` row-major in the 2×2 block), then `m = merging_layer · v` | PatchMerger (ref_pixtral.py:1425-1530, 179-200) |
| adapter | `w_out(gelu_tanh(w_in(m)))`, no biases | VisionLanguageAdapter (ref_pixtral.py:1406-1424, ref_model.py:1239-1244) |

`VisionParams::from_json_text` (`vision.cpp:46`) never throws. If the configuration is outside what the engine implements, it records `supported=false` plus a reason in `why`, and `require()` (`:103`) throws only when vision is actually used. Unsupported configurations:

- missing fields;
- `hidden % heads != 0` or `head_dim % 4 != 0`;
- `channels != 3`;
- a projector other than `""` / `"patch_merge"`;
- adapter bias;
- exact (non-tanh) GELU.

### 2.2 Execution order: merge-block-major tokens and a permuted merging weight

The tower runs its N tokens in merge-block-major order: the 4 patches of each 2×2 block are consecutive (`vision.cpp:550-568`). This changes no values:

- Attention has no mask, and RoPE uses each token's own (row, col), so attention is permutation-equivariant.
- Every other op is per token.

The block outputs are therefore the same values in a different row order. With that order, the merger input `v[t]` is just rows `4t..4t+3` of `y`, viewed as `[N/4, 4·H]`. At bind time the merging weight's columns are permuted once (`W'[r][j·H + d] = W[r][d·4 + j]`, `vision.cpp:217-265`; owned copy, stored dtype). So the merger is one ordinary matmul: no gather, and no host round trip between the tower and the adapter. `tests/vision_oracle.hpp` does the opposite on purpose: natural order, an explicit unfold gather and the unpermuted weight. The CPU engine matches it to 3.3e-5 max rel.

### 2.3 Workspace and backends

`encode()` (`vision.cpp:496`) works as follows:

1. Maps one anonymous workspace sized by `layout()` (`:337`), registers it with the backend and switches the backend to deferred mode for the call. A guard flushes, unregisters, restores the deferred flag and unmaps on every path, including errors.
2. Lays out the buffers `x`, `xn`, `q|k|v`, `a` and the RoPE cos/sin table. These are aliased where lifetimes allow:
   - the patches live in `a` until the first attention;
   - the FFN slices `g`/`u` live in `q|k|v`;
   - the adapter activations live in `k`/`v`.
3. Runs `run()` (`:448`) through `Exec` (`:366`):
   - **Metal:** the caller's backend. Projections are chunked at `mm_chunk = 1024` tokens; this bounds the backend's split-K scratch (`mma_part_`, which never shrinks). There is one `submit()` per layer, so the GPU starts a layer while the next one is encoded.
   - **CPU:** a private `CpuBackend` driven by token-range worker threads. Every op is per token or per query row, so the result is **bitwise independent of the thread count**; this is tested with 1 vs 4 threads and with chunk sizes.

The BF16 projections use the tensor-unit route (`DenseW.wide = true`: x as fp16 hi + lo, ~f32-class, `|x| < 65504`) when Metal 4 is available, and the wide f32 kernels otherwise. `Options::tensor_units = false` selects the token-tiled f32 kernel. Tensor-unit vs tiled vs deferred vs sync is covered by `test_vision_model`.

**Flash attention** (`vision_kernels.metal:99`): one threadgroup handles 32 queries of one head with 4 simdgroups × 8 rows.

- Each key block of 32 rows is staged in threadgroup memory, which is reused for Q, K, V and O.
- `S = Q·Kᵀ` and `O += P·V` use `simdgroup_float8x8`.
- The online softmax uses 4 lanes per row with `simd_shuffle_xor` reductions; rescaling is a `diag(α)` matrix multiply. Nothing of size n² is ever materialized.
- Grid: `(⌈nq/32⌉, heads) × 128`. Instantiated for head_dim 8 / 16 / 32 / 64 / 128.
- The CPU reference (`ref::attention_row`) uses f32 dot products and double exp/sums. The Metal op falls back to it for an unsupported head_dim, `nk ≤ 0`, or misaligned pointers.

`rope_pairs` is compiled with FMA contraction off and is bitwise the CPU reference. `silu_mul` uses a stable sigmoid with `precise::exp`. `gelu_tanh` uses `precise::tanh`.

### 2.4 Metal region semantics (`backend_metal.mm:202-245`)

The tower registers ranges inside dense.bin. When the engine runs with `--dense bf16`, the whole dense mapping is already registered. Encode also registers and unregisters a transient workspace. `register_region` therefore gained the following semantics:

- **Same (base, len):** a reference count.
- **A range already covered by a registered region:** absorbed (`covered_`), so the matching `unregister_region` is a no-op.
- **A region containing earlier ones:** tracked in `outer_`; `resolve_region()` falls back to it.

`unregister_region` waits for queued work and then drops the binding, so no stale `MTLBuffer` over unmapped memory survives. `test_vision_regions` covers nesting, coverage, outer fallback, refcounts and re-registration after unmap.

### 2.5 Engine integration (`model.hpp:421-458`)

- **Embedding overrides:**
  - `forward(..., const float* const* emb)` (`model.cpp:1704`): when `emb[t]` is non-null, it replaces `embed(tokens[t])` in all S residual streams (`:1743`).
  - `prefill(tokens, slot, emb)` (`:1886`) slices `emb` per chunk. An empty `emb` is the plain call, and a size mismatch throws.
  - KV, decode and MTP code are untouched. Null overrides and own-row overrides are bitwise equal to the plain path on both backends.
- **Lazy tower:** `encode_image()` (`:1898`) does nothing until the first call. That call joins the startup dense prefault, constructs the `VisionModel` (bind = name lookup + shape/dtype checks, plus the owned f32 norms and the permuted merging weight), prefaults its pages (`warm_threads` readers), and attaches it (register + `make_resident`). While loaded:
  - `dense_live_ranges()` includes the tower ranges (`:1018`), so `drop_dead_dense_pages` leaves them alone;
  - the tower stays out of dense quantization (it was always excluded).

  `release_vision()` (`:1929`) detaches, frees and re-drops the dead dense pages (int8 dense mode). `~NemoModel` releases the tower first (`:1201`).
- **CLI `chat --image`** (`main.cpp:1605-1655`, `:1723-1790`):
  1. The image is decoded, preprocessed and encoded once, before the first turn.
  2. The tower is then released, so its ~3.3 GB leave the resident/registered set before decoding.
  3. The `[Wt·Ht, dim]` rows stay in host memory (≤ 37 MB at the maximum size) for any later full re-prefill.
  4. The image is attached as a trailing `Chunk::image(w, h)` of the first user message; the template's image-first rule orders it.
  5. Each turn's `emb` vector points the `[IMG]` positions `offset + y·(Wt+1) + x` at row `y·Wt + x`, after checking the token ids and the grid against the encoder's.

  Prefix reuse stays id-based. That is sound because a conversation carries exactly one image and `/reset` drops it.
- **`nemo vision`** (`main.cpp:1656`): runs without a `NemoModel`: one `WeightStore`, the backend (`TimedBackend`-wrapped, so `--log-level debug` gives kernel events), and the `VisionModel`. No arena, KV cache, dense quantization, text weights or tokenizer are touched.

## 3. Preprocessing fidelity (mistral_common image.py:107-221)

| step | implementation | fidelity |
|---|---|---|
| `_convert_to_rgb` | `rgba_over_white` with PIL's integer paste blend `DIV255(bg·(255−a) + src·a)` | **exact**: `pil_blend` is checked against the closed form for all 65536 (src, a) pairs |
| grid | `chat::ChatTemplate::image_grid` (the single source; Python half-to-even round) | exact (already tested in the tokenizer round) |
| `cv2.resize(float32, INTER_CUBIC)` | The generic **float** path (`image_io.cpp:26-90`). Keys cubic with A = −0.75; `fx = float((dx+0.5)·scale − 0.5)`; floor + replicate clamp; horizontal pass `((S0a0+S1a1)+S2a2)+S3a3` without FMA; vertical pass in the fused nesting of arm64 NEON `VResizeCubicVec_32f`; same size = copy. No fixed-point table (that only applies to 8U/16U sources, per the audit) | Golden 4→2 case `{40.625, 236.875}` exact. Max abs 5.8e-4 (of 255) vs a float64 evaluation of the same formula, i.e. pure f32 rounding |
| `normalize` | `x/255` in f32, then `(x − mean)/std` in f64 (the tuples promote), stored f32, CHW | exact op order |
| patchify | Row-major patch grid, each patch flattened as (C, 14, 14) | exact (`pack_image_patches`) |

**Residual cv2 risk:**

1. On x86, OpenCV may run an IPP or AVX path with different summation order or FMA, which could change the last bit or two of a resized float. Our order follows the arm64 build, which is what a Mac reference run would use.
2. OpenCV versions that changed `interpolateCubic` coefficient rounding would differ at about 1e-7 relative.

Either way the effect after normalization is about 1e-6, far below the bf16 noise of the reference tower.

### 3.1 Decoding (`image_io.mm`)

The **raw path** is exact w.r.t. PIL for PNG / TIFF / BMP and most images. It reads the decoded samples straight from the `CGImage` data provider: no colour management, no premultiplication. It handles 8- and 16-bit RGB / RGBA (straight alpha) / gray / gray+alpha in any byte order. 16-bit samples keep their high byte (PIL's `;16B` unpackers). The exception is plain 16-bit gray: PIL opens it as `I;16` and clips to 255 when converting to RGB, and the raw path does the same (`image_io.mm:88-100`).

Everything else is drawn by CoreGraphics into a white-filled RGBA8 context in the image's own RGB colour space (sRGB for non-RGB models). This covers palette, CMYK, Lab, float and premultiplied images.

**Known differences from PIL:**

- **JPEG:** Apple's decoder vs libjpeg-turbo in Pillow can differ by a few levels per pixel (IDCT and upsampling). This is the largest remaining preprocessing risk for photos. A PNG is exact.
- **RGB PNG with `tRNS`:** PIL's mode is `"RGB"` and MC passes it through, ignoring the transparency. ImageIO exposes an alpha channel, which we composite over white. This only matters where tRNS-transparent pixels exist.
- **Premultiplied sources:** may differ by ±1 from rounding.
- **CMYK and Lab:** colour-managed here, naive in PIL.
- **16-bit gray:** the `I;16` clip rule follows Pillow's `Convert.c`; I did not verify it against a real Pillow run.
- **EXIF orientation:** not applied. This matches `Image.open` + MC, which do not apply it either.

## 4. Spec notes (deviations, clarifications)

- **Image grid configuration.** `NemoTokenizer` does not parse tekken.json's `"image"` block, and I was not allowed to open the real tekken.json. The CLI therefore takes the grid parameters (patch 14, max 1540, merge 2) from params.json's `vision_encoder` and puts them into the chat template's `ImageConfig` (`main.cpp:522`, `:915`). The values are identical for this checkpoint per the task facts, and the synthetic tekken.json carries the same block. **Parent:** confirm that tekken.json `image` = {14, 1540, 2}.
- **`--json`.** "Prints one JSON line" was implemented within the CLI's exit protocol, which says the last stdout line is the summary object. For `nemo vision`, that summary carries `width_tokens, height_tokens, tokens, dim, resized_width, resized_height` at the top level, plus `out`, `backend` and a `vision` object with timings and bytes. With `--json`, it is the **only** stdout line. Without it, a human-readable line comes first. Parse the last line.
- **`unconsumed_tensors`** in the load-time schedule still lists the tower tensors. They are consumed lazily, not at load. This is cosmetic, and I left it alone to keep text-only startup unchanged.
- **Dense mode `bf16`:** the whole mapping is GPU-registered and nothing is dropped at load. The tower ranges are then covered registrations (§2.4), so `release_vision` drops nothing.
- **Reference precision.** The reference runs bf16 end to end; this engine runs f32 activations with BF16 weights. Parity against the reference should be judged at bf16 scale (rel-L2 ~1e-2 on the embeddings is normal), never bitwise.
- **RoPE angles:** f32 `row·f` as in torch. cos/sin are taken in double and rounded to float, i.e. correctly rounded, while torch's float cos/sin may differ by 1 ulp.

## 5. Test evidence (synthetic only)

Final runs on this branch:

| suite | result |
|---|---|
| `bash tests/run_orchestrator.sh` (opt + san) | opt 21/21 (324 checks) + ASan/UBSan 21/21 (324 checks), 0 failed |
| `bash tests/run_metal.sh all` (opt + san) | opt 25/25 (261 checks) + ASan/UBSan 25/25 (261 checks), 0 failed |
| `bash tests/run_diag.sh all` | opt 13/13 (647 checks) + ASan/UBSan `--quick` 8/8 (282 checks), 0 failed |
| `make test-router` | 29/29 (553 checks), 0 failed |
| `make -f tests/kvsam.mk test-kvsam` | 19/19 (18628 checks), 0 failed |
| `make -f tests/diag.mk nemo` | builds |

Vision checks in detail:

- **Preprocessing** (`test_orchestrator.cpp:1567`):
  - `pil_blend` exact for all 65536 inputs;
  - RGBA over white;
  - cv2 golden 4→2 `{40.625, 236.875}`;
  - resize vs a float64 formula ≤ 5.8e-4;
  - replicate borders, the same-size copy, normalize and patchify layout;
  - `preprocess_rgba` == the composed steps;
  - grid via `image_grid`.
- **Params** (`:1634`): parsing of the real-shaped block, the text `norm_eps` used for the pre-projector eps, and each unsupported configuration rejected with a reason without throwing.
- **CPU encoder** (`:1682`), synthetic tower (hidden 64, 4 heads, inter 128, 2 layers, patch 14, merge 2) on patch grids 2×2 / 4×4 / 4×6 / 6×2 (28×28 px → 1 token, 56×56 → 4, plus non-square):
  - vs the f64 natural-order oracle: max rel 3.3e-5;
  - CPU threads 1 == 4 bitwise; `mm_chunk 3` / `ffn_chunk 5` == defaults bitwise;
  - a grid that is not a multiple of the merge size throws.
- **Prefill** (`:1715`):
  - text-only on the vision checkpoint == the text checkpoint, bitwise, and nothing about the tower is loaded;
  - null and own-row overrides == plain, bitwise;
  - an image chat turn is chunk-size invariant (chunk 1 == 8 == 64, bitwise), and its logits differ from the same ids with plain `[IMG]` token embeddings;
  - decode continues normally after an image prefill;
  - release + re-encode is bitwise.
- **Metal ops** (`test_metal_equiv.cpp:2716`):
  - `rope_pairs`: bitwise (q + k, and q alone);
  - `attention`: every compiled head dim (8 / 16 / 32 / 64 / 128), including n = 17 / heads 3 / hd 8, tails (n % 32 ≠ 0), nq ≠ nk, n = 1 and a sharp softmax. rel-L2 < 1e-5 everywhere; max rel ≤ 1.2e-5 for normal cases and 5.6e-4 for the deliberately ill-conditioned (q × 6) softmax, where rel-L2 is still 1.5e-6. hd 24 (no kernel) falls back to the reference, bitwise;
  - `silu_mul` (out aliasing g): 1.8e-7; `gelu_tanh`: 1.2e-6.
- **Region semantics** (`:2775`): in-place binding exactly while registered; a covered range is absorbed and its unregister is a no-op; the same range twice nests; the last unregister drops the binding; the outer-region lookup works.
- **Metal vs CPU encoder** (`:2821`), patch grids 2×2 … 8×10 (4–80 patches):
  - tower + adapter: tensor-unit 4.7e-5, tiled 4.3e-5; deferred == sync, bitwise; also with unregistered (staged) weights;
  - `NemoModel::encode_image`: Metal vs CPU 3.5e-5;
  - image prefill: Metal own-row overrides == plain, bitwise;
  - cross-backend logits with the same rows: 1.1e-2 rel-L2, argmax equal. This matches the text-only control on the same synthetic model (1.0e-2), which is the known flip envelope of these random models, not a vision effect;
  - after `release_vision`, a text prefill == a fresh Metal model, bitwise.
- **Decode** (`:2918`): a straight-alpha PNG (alpha 0 / 255 / random) written with `write_png_rgba` and read back with `decode_file` is bitwise PIL's paste-over-white; an opaque PNG passes RGB through; a non-image file throws.
- **CLI** (`test_diag.py:634`; opt and the ASan/UBSan pass):
  - `nemo vision --json` gives exactly one stdout line, with grid keys equal to MC's formula for 61×37 RGBA (3×2) and 1600×20 RGB (downscaled → 55×1);
  - the file holds `tokens·dim` finite f32 values;
  - the log has one `vision` event;
  - CPU runs are bitwise reproducible;
  - Metal vs CPU rel-L2 6.4e-7 / 7.7e-7;
  - Metal debug kernel events include the four new ops;
  - usage errors: no `--out`; `--image` with `--spec lookup`; `bench --image`;
  - runtime errors: missing image; text-only checkpoint ("no vision encoder");
  - `chat --image` on CPU and Metal: 2 turns, one `vision` event, the image rows in the first prefill, and no vision block without `--image`.

## 6. Timings and memory

All timings are synthetic, M-series GPU (`test_vision_timing`, `test_metal_equiv.cpp:2947`), with real dims (hd 128, 2048-wide projections) on random data:

| op | size | Metal |
|---|---|---:|
| flash attention, 2 heads × 128 | n = 12100 (1540×1540 image) | 38–40 ms (39.4 / 39.7 in the final runs) |
| flash attention, 2 heads × 128 | n = 4096 | 4.8 ms |
| BF16 2048×2048, 1024 tokens | tensor units / tiled | 0.60–0.66 ms / 7.41 ms |
| BF16 6144×2048, 1024 tokens | tensor units / tiled | 1.36–1.39 ms / 21.7 ms |

**Estimated 30-layer tower:**

| image | tensor units | tiled f32 |
|---|---:|---:|
| 1540×1540 (12100 patches) | **≈ 11.5–12 s** | ≈ 43 s |
| ≈ 900×900 (4096 patches) | ≈ 2.0 s | ≈ 12.5 s |

At the maximum size, attention dominates: 16 heads ≈ 8 × 39 ms per layer ≈ 9.4 s of the ~12 s. That is the optimization target if large images matter, for example by splitting key blocks across threadgroups (flash-decoding style) or using fp16/bf16 tensor-unit QK/PV.

**Memory:**

- **Tower weights:** 3.34 GB BF16 in dense.bin, used in place (no copy). They are faulted and GPU-registered while loaded: ≈ 3.30 GB resident, which excludes the merging weight. The rest is the owned buffer: the permuted BF16 merging weight (33.5 MB) plus the f32 norms (0.5 MB). `chat --image` releases all of it after encoding.
- **Workspace** (transient, unmapped after `encode`), for the maximum image, N = 12100, H = 2048:

  | buffer | floats |
  |---|---:|
  | `x`, `xn`, `a` | 3 · N·H |
  | `q\|k\|v` | 3 · N·H |
  | RoPE table | N·128 |

  That is 150.2 M floats = **601 MB (573 MiB)**. The patches, the FFN slices (2048-token chunks) and the adapter buffers are aliased inside these.
- **Host:** patches N·588·4 = 28.5 MB; output 3025·3072·4 = 37 MB (kept for the chat session).
- **Metal split-K scratch:** bounded by `mm_chunk = 1024`.

The `vision` event and summary report `weight_bytes`, `resident_bytes`, `workspace_bytes` and per-phase ms (decode, preprocess, bind, prefault, attach, encode) for the real run.

## 7. Known gaps

- **One image per conversation:**
  - no multi-image requests or batching across images;
  - `/reset` drops the image;
  - a second image needs a new session.

  Multiple images would need per-placement rows in `image_rows` and one `encode_image` per image; the engine side (`prefill` with `emb`) already supports any number of rows.
- **Template edge cases:**
  - Exactly one image per conversation is checked: the grid must match the encoder's and every position must be an `[IMG]` id.
  - An empty assistant reply makes the next user message merge with the image message. The template still renders it, with the image then not trailing. I did not test this.
- **EXIF orientation:** not applied (this matches MC).
- **Formats:** whatever ImageIO decodes. The exactness caveats for JPEG, tRNS, CMYK and 16-bit gray are in §3.1.
- **MTP / speculative decoding with images is untested and rejected.** `chat --image` requires `--spec off` / `--mtp off` (usage error otherwise), because the speculative sessions prefill token ids only. Supporting it means passing `emb` through `MtpSession` / `LookupSession` / `AutoSession` `start()`. Decode after the image prefill is ordinary text decode.
- **Real weights:** never run here. The parent must check:
  - real-weight parity vs an independent reference, at bf16 tolerance;
  - the real resident delta;
  - end-to-end chat coherence on an image.

## 8. CLI usage

```
# encoder only: raw little-endian f32 [tokens, dim] + the closing JSON line
build/nemo vision --weights-dir weights --image photo.png --out /tmp/emb.f32 --json [--backend metal]
# -> {"status":"ok","cmd":"vision","exit_code":0,"width_tokens":W,"height_tokens":H,"tokens":W*H,"dim":3072,
#     "resized_width":..,"resized_height":..,"out":"/tmp/emb.f32","backend":"metal",...,"vision":{...timings...}}
#   numpy: np.fromfile("/tmp/emb.f32", "<f4").reshape(tokens, dim)

# chat with an image on the first user message (plain decoding)
build/nemo chat --weights-dir weights --backend metal --image photo.png
```

Other flags: `--log-file F` (one `vision` event: grid, image size, phase ms, bytes), `--log-level debug` (Metal kernel events of the tower), `--kernels-dir`, `--dense-warm-threads N` (tower prefault readers, default 8).

## 9. Parent wiring at merge (root `Makefile`, not edited here)

1. **Sources** for every engine target that compiles `src/core/model.cpp` (the `nemo` CLI and any test binaries built from the root Makefile):
   - `src/core/vision.cpp` and `src/core/image_io.cpp` (vision is referenced from model.cpp; image_io.cpp is used by main.cpp and the tests);
   - also `src/core/image_io.mm` for binaries that call `image::decode_file` / `write_png_rgba`: the `nemo` CLI and the Metal test harness.
2. **Link flags:** `-framework ImageIO -framework CoreGraphics` on every link line that includes `image_io.mm`: the root Makefile's `nemo` target, `tests/diag.mk` (done), and `tests/run_metal.sh` (done). `tests/run_orchestrator.sh` compiles `vision.cpp` + `image_io.cpp` but not the `.mm` (CPU-only, no Objective-C), so it needs no frameworks today. If a root-Makefile orchestrator target compiles `image_io.mm`, add the two frameworks there.
3. **Kernels:** `kernels/vision/vision_kernels.metal` is compiled at runtime from the kernel source root (same mechanism as the other `kernels/*/*.metal`). Install/copy rules that ship kernels must include `kernels/vision/`.
4. **Tests:** `tests/run_diag.sh` now also writes `build/diag/vision` (`diag_synth vision`). No root changes are needed beyond the existing `test-diag` hook.
