# Vision parity oracle: `tools/vision_parity.py` vs `nemo vision` (issue #5 follow-up)

Branch `vision-parity`, off main `d7028a0`. **No real weights were opened or run here.** Every number below comes from synthetic weights:

- the repo's mini-model (`build/diag_synth vision`);
- a 2-layer random BF16 tower at the checkpoint's real widths, written under `build/`.

The real-weight run is the parent's job; the commands are in §6. No engine source was changed, and the root Makefile is untouched.

## Result

`tools/vision_parity.py` is a standalone, numpy + Pillow reference for the image encoder:

- mistral-common preprocessing;
- the Pixtral tower in natural patch order;
- the F.unfold 2×2 merge with the stored merging weight;
- the GELU-tanh adapter.

It computes in float64 on the exact BF16 weights and compares the result with the f32 file from `nemo vision --out`. It reads only the vision tensors' byte ranges from `dense.bin`, and its peak RSS is about 1 GB. `tools/vision_parity_real.sh` wraps the whole real-weight run: test images, `realrun_lock`, and one result row per image.

Synthetic evidence (52/52 self-test checks):

| comparison | rel-L2 (embeddings) |
|---|---|
| engine vs f64 reference, mini model (hidden 64, 2 layers), 8 images, CPU and Metal | 2.0e-7 to 9.3e-7 |
| engine vs f64 reference, **real widths** (2048 / hd 128 / 6144 / 3072, random weights, 2 layers), 48 and 169 tokens | Metal 1.1e-6, CPU 2.7–2.8e-6 |
| bf16-emulated reference vs f64, same runs ("bf16 floor") | 5.6e-3 to 8.9e-3 |
| preprocessing vs mistral-common 1.8.5 `transform_image` (RGB / RGBA / L / P / JPEG / downscale) | **bitwise** (max abs 0) |
| JPEG: engine (ImageIO decode) vs reference (PIL decode) | 1.6e-2 to 2.3e-2: decoder gap, not the tower |
| JPEG: engine vs reference decoded via `sips` (ImageIO) | 8.0e-7 / 1.2e-6 |
| six of seven injected reference bugs (merge order, RoPE layout, missing norm, patch layout) | 0.18 to 1.25, all caught at tol 1e-3 |

**Expectation for the real checkpoint:**

- Engine vs f64 reference: rel-L2 ≲ 1e-4, so `verdict: pass` at the default `--tol 1e-3`.
- `bf16_floor` (what a bf16 torch/vLLM reference would differ by) is likely around 1e-2 to 5e-2 at 30 layers.
- The "~1e-2 at worst" scale applies only when comparing against a bf16 stack. Against this f64 oracle the engine should sit 100× or more below the floor; the JSON reports the ratio as `compare.vs_bf16_floor`.

## 1. How the script works

### 1.1 Pipeline and reference sources

Sources: `~/.hermes/cache/scratch/ref_pixtral.py`, `ref_model.py` and mistral-common 1.8.5 `tokens/tokenizers/image.py`.

| step | reference | `vision_parity.py` |
|---|---|---|
| weights | native layout `manifest.json` `{f, off, n, dt, shape}`; trainer names (`mm_embeddings.` prefix, `vision_language_projection.{0,2}`), ref_model.py `_trainer_vision_mapper` | `Weights.get`: `os.pread` of exactly that byte range; BF16 / F16 / F32 decoded exactly to f32; one tensor at a time; the file is never mapped as a whole |
| config | `VisionEncoderArgs` from params.json `vision_encoder`; text `dim`; `pre_mm_projector_norm.variance_epsilon = rms_norm_eps` (ref_model.py:1248-1252) | `VisionCfg` (pre-projector eps = params `norm_eps`; GELU from `projector_gelu_tanh_approximate`; the merger exists iff `mm_projector_id == "patch_merge"`) |
| grid | `_image_to_num_tokens` (image.py:182-195); the tokenizer's `ImageConfig` comes from tekken.json `image` | `mc_num_tokens` (Python `round`, half to even). The grid config is read from `WEIGHTS/tekken.json` when present, as mistral-common does. A difference from params.json (which the engine uses) goes into `notes`, and the nemo grid check then exits 3 |
| decode + RGB | `Image.open` + `_convert_to_rgb` (image.py:107-118) | the same code, verbatim. `--sips` first converts through Apple ImageIO, i.e. the engine's decoder |
| resize | `cv2.resize(float32, (Wt·28, Ht·28), INTER_CUBIC)` | cv2 if importable. Otherwise `resize_bicubic_np`, a transcription of cv2's float path: A = −0.75, `fx = float((dx+0.5)·scale − 0.5)`, replicate border, f32. JSON `resize_path` says which ran |
| normalize | `x/255` (f32), `(x − mean)/std` (the tuples promote to f64), CHW (image.py:121-143) | `mc_normalize`, verbatim |
| patchify | `pack_image_patches`: row-major grid, each patch flattened as (C, 14, 14) | `pack_patches`. The self-test checks patchify + linear against a direct stride-14 conv |
| patch embed, `ln_pre` | `F.linear(patches, patch_conv.reshape(H, −1))`; RMSNorm 1e-5 | same |
| 2D RoPE | `precompute_freqs_cis_2d`: `freqs[i] = θ^(−2i/hd)`; complex entry `k < hd/4` = row·`freqs[2k]`, entry `hd/4+k` = col·`freqs[2k+1]`; consecutive (even, odd) pairs as complex (`_apply_rotary_emb_vit_complex`) | `rope_tables` / `apply_rope`. f64 frequencies in f64 mode; float32 like torch in the f32 / bf16 modes |
| attention | full bidirectional, one image = one sequence, scale `1/√hd`, no mask | `attention`: plain softmax, query blocks of 1024 rows (bounded memory, exact) |
| block | `x + wo(attn(rope(wq·xn), rope(wk·xn), wv·xn))`, then `+ w2(silu(w1·xn) ⊙ w3·xn)`; pre-norm 1e-5; `gate_up_proj` shard 0 = w1, shard 1 = w3 | `block` |
| pre-projector norm | RMSNorm(eps = text `norm_eps`) | same |
| merger | `get_sub_grids`: `view(h, w, d).permute(2, 0, 1)` → `F.unfold(k = s, stride = s)` → `view(−1, L).t()` → `merging_layer` (stored weight, **not** permuted) | `unfold_merge`: an explicit F.unfold (row `c·s² + ki·s + kj`, column `bi·(w/s) + bj`). The self-test checks it bitwise against the second reference form, `_make_merge_indices` + `_merge_patches_by_index` (`merge_by_index`) |
| adapter | `w_out(gelu(w_in(m)))`, tanh or erf per config, optional biases | `gelu` (both variants), optional biases |

**Independence.** None of the engine's code or fusion tricks were consulted or reused. The engine runs merge-block-major token order, a permuted merging weight, fp16 hi+lo tensor-unit projections and flash attention. The script uses natural order, the stored merging weight, plain f64 matmuls and a plain softmax. It shares no code with `tests/vision_oracle.hpp` (C++). It also differs from that oracle in input: it takes an image file through mistral-common semantics instead of engine-made patches.

### 1.2 Precision modes and the bf16 floor

| `--precision` | meaning |
|---|---|
| `f64` (default) | weights decoded exactly from BF16, every op in float64: "true math" with the checkpoint's weights |
| `f32` | same math in float32 (numpy sgemm, about 4× faster GEMMs) |
| `bf16` | approximately emulates a bf16 torch/vLLM run: inputs cast to bf16; every op's output (linear, norm, RoPE, attention, residual add, SiLU·up, GELU) rounded to bf16 with round-to-nearest-even; matmuls accumulate in f32; P is rounded to bf16 before P·V (flash-attn style) |

By default the bf16 emulation runs in lockstep with the primary precision, so each tensor is still read once. The JSON reports:

- `bf16_floor`: rel-L2 of the bf16 emulation vs the primary run;
- `compare.vs_bf16_floor`: the engine's rel-L2 divided by the floor.

The floor is the scale at which a bf16 reference stack (vLLM) itself deviates from exact math. `--no-bf16-floor` skips it.

### 1.3 Output, verdict and exit codes

The last stdout line is a JSON summary; progress goes to stderr. Its keys:

- `grid` (image size and mode, `width_tokens` / `height_tokens` / `tokens`, `resized_*`, the patch grid), `resize_path`, `decoder`;
- `compare` {`rel_l2`, `cosine`, `max_abs`, `mean_abs`, `ref_rms`, `token_rel_l2` {`worst`, `worst_index`, `worst_rc` = (row, col) in the merged grid, `median`, `p95`}, `token_cosine_min`, `vs_bf16_floor`};
- `bf16_floor`;
- `activations` (max |x| at every projection input, plus `fp16_range_ok`: the engine's Metal tensor-unit route feeds projection inputs as fp16 hi + lo and needs |x| < 65504);
- `reference` (shape, finiteness, rms, wall time, bytes read), `nemo` (bytes, shape, finiteness), `grid_match`, `notes`, `verdict`.

| exit | verdict | meaning |
|---|---|---|
| 0 | `pass` (or `reference_only`) | rel-L2 ≤ `--tol` (default 1e-3 against f64 / f32; 3e-2 for `--precision bf16`) |
| 1 | `FAIL`, `nemo_nonfinite` | rel-L2 above tol, or NaN/Inf |
| 2 | `error` | setup or usage (missing file or tensor, unsupported dtype, image above `--max-tokens`) |
| 3 | `shape_mismatch`, `grid_mismatch` | the embedding file is not `tokens × dim × 4` bytes, or nemo's grid keys disagree with mistral-common's |

### 1.4 Debug and isolation tools

- **`--dump-stages DIR`**: `.npy` (f32) arrays of `00_patches`, `01_patch_embed`, `02_ln_pre`, `03_layer00` and the last layer (`--dump-all-layers` for every layer), `04_tower_out`, `05_pre_mm_norm`, `06_merged`, `07_adapter_hidden`, `08_adapter_out`, `ref_embeddings`.
- **Layer bisection without engine changes:**
  - `--layers N --make-truncated-dir D` writes `D` as symlinks to every weights file plus a `params.json` with `num_hidden_layers = N` (0 bytes of weights copied);
  - `nemo vision --weights-dir D` then runs N blocks plus the full head;
  - compare it with `vision_parity.py --layers N`, or in one step with `--nemo build/nemo --nemo-weights-dir D --layers N`.

  This is verified on synthetic weights: N = 1 matches at 7.6e-7 (mini model) and 9.5e-7 (real widths).
- **`--sips`:** decode through ImageIO (the engine's decoder) to separate JPEG decoder deltas from the tower.
- **`--inject {merge_concat, merge_kswap, rope_swap, rope_neox, gelu_flip, no_pre_mm_norm, patch_hwc}`:** deliberately break one reference step (negative controls).
- **`--estimate [--grid WxH]`:** FLOPs, weight bytes and peak memory at real dims, plus a GEMM probe on small random matrices.
- **`--make-test-images DIR [--photo SRC]`:** the image set of §6.
- **`--max-tokens K` (default 1024):** refuses larger images before any weight is read. The maximum 55×55 image costs about 76 TFLOP.

## 2. Dependencies

- **System `python3`** (Homebrew 3.15.2) has **no numpy, Pillow or OpenCV**. The script then exits 2 with a message; `--help` still works.
- **Venv used here** (already exists): `~/.hermes/cache/scratch/vparity/venv`. It has Python 3.12.16, numpy 2.5.5 (Accelerate BLAS), Pillow 13.0.0, opencv-python-headless 5.1.0, and mistral-common 1.8.5 (from the local wheel; used only by the self-test cross-check). To recreate it:

  ```
  uv venv --python /opt/homebrew/bin/python3.12 ~/.hermes/cache/scratch/vparity/venv
  VIRTUAL_ENV=~/.hermes/cache/scratch/vparity/venv uv pip install numpy pillow opencv-python-headless
  # optional, self-test only:
  VIRTUAL_ENV=~/.hermes/cache/scratch/vparity/venv uv pip install ~/.hermes/cache/scratch/mc/mistral_common-1.8.5-py3-none-any.whl
  ```

- **OpenCV is optional.** Without it the numpy cv2 transcription runs; it is within 3.3e-4 (of 255) of cv2 5.1.0 over 6 up/down cases. A full self-test in a cv2-less venv (`~/.hermes/cache/scratch/mc2/venv`, Python 3.15) passes 45/45; the 3 cv2-only checks are skipped, and engine parity there is 2.0–8.5e-7.
- **torch is not used.**

## 3. Self-test evidence (synthetic only)

```
~/.hermes/cache/scratch/vparity/venv/bin/python -I tools/vision_parity.py --self-test [--real-dims]
```

- The self-test refuses any weights dir whose manifest `model` does not start with `SYNTHETIC`.
- It builds `build/vparity/synth` (`make -f tests/diag.mk diag-synth` + `build/diag_synth vision`) when missing, and generates its PNG/JPEG inputs under `build/vparity/selftest`.
- Engine sections use `build/nemo` (`make -f tests/diag.mk nemo`) when present.
- Result: **52/52 checks, 5.8 s** (with `--real-dims`).

**A. Preprocessing**

- The grid formula equals mistral-common `_image_to_num_tokens` on 13 sizes (1×1, 28×28, 29×28, 61×37, 1540², 1541², 1600×20, 3000×100, 4621×1540, …).
- The cv2 golden 4→2 case `{40.625, 236.875}` is reproduced by both cv2 and the numpy path.
- The patches are **bitwise equal** to `mistral_common.transform_image` + `pack_image_patches` on six images: RGB, RGBA (alpha 0 / 255 / random), L, P (palette), JPEG, and a 1600×20 downscale.
- Patchify + linear == a stride-14 conv2d.

**B. Reference invariants (f64)**

| check | result |
|---|---|
| f32 vs f64 | 7.0e-7 |
| bf16 emulation vs f64 | 7.7e-3 |
| permutation equivariance (shuffled token order, positions kept) | 8.4e-16 |
| attention chunked (7 rows) == unchunked | bitwise |
| F.unfold merge == merge-indices merge | bitwise |
| merge layout `v[4d + j]` | checked |
| RoPE real form == complex form | checked |
| 2D RoPE scores depend only on (Δr, Δc) | checked |
| RoPE preserves norms | checked |
| attention == naive einsum (n 17, heads 3, hd 8) | checked |

**C. Engine parity, mini model** (hidden 64, 4 heads, hd 16, 2 layers, text dim 64). Engine vs the f64 reference, rel-L2:

| image (tokens) | CPU | Metal | bf16 floor |
|---|---:|---:|---:|
| rgb 61×37 (6) | 9.3e-7 | 6.0e-7 | 6.1e-3 |
| rgba 61×37 (6) | 7.9e-7 | 4.4e-7 | 7.2e-3 |
| solid 28×28 (1) | 8.5e-7 | 3.4e-7 | 8.9e-3 |
| photo-like 200×150 (48) | 7.8e-7 | 4.5e-7 | 7.7e-3 |
| wide 1600×20, downscale (55) | 7.9e-7 | 5.5e-7 | 6.7e-3 |
| gray 45×30, L (4) | 8.4e-7 | 5.3e-7 | 7.3e-3 |
| palette 40×40, P (4) | 5.0e-7 | 2.0e-7 | 5.6e-3 |
| **JPEG 200×150 (48), PIL decode** | **1.6e-2** | **1.6e-2** | 7.0e-3 |
| JPEG, reference decoded via `sips` (ImageIO) | 8.0e-7 | n/a | n/a |

Other engine checks:

- The grid keys of every `nemo vision --json` match.
- A truncated dir (1 of 2 layers) matches `--layers 1` at 7.6e-7. Against the 2-layer reference the gap is 0.33, so the truncation really takes effect.

**Negative controls** (engine noise 7.8e-7 on the same image):

| injected bug | rel-L2 vs engine | caught at tol 1e-3 |
|---|---:|---|
| `merge_concat` (concatenate 4 patch vectors instead of the channel-major unfold) | 1.25 | yes |
| `merge_kswap` (column-major j inside the 2×2 block) | 0.27 | yes |
| `rope_swap` (row/col frequency halves swapped) | 0.19 | yes |
| `rope_neox` (rotate halves instead of consecutive pairs) | 0.34 | yes |
| `no_pre_mm_norm` | 0.18 | yes |
| `patch_hwc` (patch flattened as (14, 14, C)) | 0.93 | yes |
| `gelu_flip` (erf instead of tanh) | **2.2e-4** | **no**: 280× above the noise, but below 1e-3 (§4) |

**D. CLI contract**

| input | exit / verdict |
|---|---|
| wrong-size embedding file | exit 3, `shape_mismatch` |
| good file | exit 0, `pass`, `bf16_floor` and activations present |
| `--inject rope_swap` | exit 1, `FAIL` |
| `--nemo` (runs nemo itself) | exit 0, `grid_match: true` |

**E. Real widths, random weights** (`--real-dims`; `build/vparity/synth_realdims`, 285 MB BF16 synthetic). Hidden 2048, 16 heads × 128, intermediate 6144, merger 8192→2048, adapter 2048→3072→3072, 2 layers; wq/wk gain 1.5 for a less uniform softmax.

| image | tokens / patches | CPU | Metal | bf16 floor | reference f64 / bf16 time |
|---|---|---:|---:|---:|---|
| photo-like 200×150 | 48 / 192 | 2.8e-6 | 1.1e-6 | 8.1e-3 | 0.18 s / 0.07 s |
| photo-like 364×364 | 169 / 676 | 2.7e-6 | 1.1e-6 | 7.7e-3 | 0.49 s / 0.21 s |

This exercises the engine's real-size paths:

- the hd-128 flash attention;
- the 2048 / 6144 / 8192-wide BF16 tensor-unit projections;
- the 3072-wide adapter.

The largest projection input was 12.2 (`in_w2`), well inside fp16 range. Random weights have no ViT outlier features, though, so the real run's `activations` block is the real check.

`tools/vision_parity_real.sh` was also dry-run on this dir with `LOCK=` and the generated image set (photo / alpha / wide 2400×300 → 385 tokens / small / solid). Every PNG passed at 3.3e-7 to 1.2e-6, `photo.jpg+sips` passed at 1.2e-6, and the informational PIL-decoded JPEG row showed 2.3e-2. Exit 0.

## 4. Tolerances: what to expect and how to read a failure

**Why tight.** The reference and the engine multiply the **same** BF16 weights, so their only difference is activation arithmetic:

- the engine runs f32 activations;
- its Metal tensor-unit projections take x as fp16 hi + lo, which is ~22 significant bits, f32-class;
- its softmax is f32.

On synthetic weights that gives about 1e-6 at 2 layers, both at mini and at real widths. Thirty layers and real activation statistics (outlier channels, peakier attention) will grow it, but f32-class rounding through 30 pre-norm blocks should stay ≲ 1e-4. The default **`--tol 1e-3`** leaves 10× margin, and it still catches every structural bug above (all ≥ 0.18).

**Why not 1e-2.** A 1e-2 tolerance is the right scale only against a **bf16** reference. vLLM's bf16 run itself deviates from exact math by the `bf16_floor`: 6–9e-3 after only 2 layers here, and probably 1e-2 to 5e-2 after 30. Accepting 1e-2 against the f64 oracle would hide real bugs of 1e-3 to 1e-2 size.

**Reading a result:**

1. **`grid_mismatch` (exit 3).** Look at `grid_mismatch` and `notes`. If tekken.json's `image` block differs from params.json's `vision_encoder` patch / max size / merge, the engine (params) and mistral-common (tekken) disagree on the grid. REPORT-vision §4 asks the parent to confirm {14, 1540, 2}; the script now checks it on every run.
2. **`shape_mismatch` (exit 3).** The output file is not `tokens × 3072` f32.
3. **`FAIL` with rel-L2 between tol and the bf16 floor.** This is a precision problem, not a structural one:
   - check `activations.fp16_range_ok`: an input ≥ 65504 overflows the tensor-unit route;
   - rerun with `--backend cpu` (about 40 s at 169 tokens): if CPU passes and Metal fails, the problem is a Metal kernel path;
   - look at `token_rel_l2.worst_rc`: errors concentrated at specific (row, col) positions point at RoPE.
4. **`FAIL` at or above the floor (≥ 1e-2).** This is structural:
   - bisect with `--make-truncated-dir` (1 layer, then halve) and compare `--dump-stages` arrays;
   - if one layer already fails, the cause is in the patch embedding, `ln_pre`, block 0 or the head. Compare with `--layers 1 --dump-stages` and recheck the `--inject` signatures (e.g. `merge_kswap` gives ~0.3 on synthetic).
5. **JPEG.** Judge the tower only on the `--sips` row. The PIL-decoded row measures the engine's decoder fidelity against mistral-common: 1.6–2.3e-2 on random towers, which is 2–3× the bf16 floor. That makes JPEG decoding the largest remaining engine-vs-reference gap (REPORT-vision §3.1 predicted it; this quantifies it).

**GELU blind spot.** A tanh↔erf mix-up shifts the embeddings by only ~2e-4. That is resolvable only when the engine's own rel-L2 is ≲ 5e-5. If the real run reports e.g. 2e-5, run `--inject gelu_flip` on the same image to confirm the two separate. Otherwise this one detail rests on the params check (`projector_gelu_tanh_approximate`), which both the engine and the script read.

## 5. Runtime and memory at real dims

From `vision_parity.py --estimate` (GEMM probe on small random matrices: Accelerate f64 527–552 GFLOP/s, f32 1.99–2.12 TFLOP/s):

| image | tokens / patches | TFLOP (attention share) | f64 GEMM-bound | f32 | f64 + bf16 floor |
|---|---|---:|---:|---:|---:|
| 364² / Valley Light thumbnail 356² | 169 / 676 | 2.34 (5 %) | 4.4 s | 1.2 s | 5.8 s |
| wide 2400×300 | 385 / 1540 | 5.65 (10 %) | 10.4 s | 2.7 s | 13.5 s |
| 896×672 | 768 / 3072 | 12.4 (19 %) | 23 s | 6 s | 30 s |
| 1540² (max; needs `--max-tokens 0`) | 3025 / 12100 | 75.8 (48 %) | 137 s | 36 s | 178 s |

Measured at real widths (2 layers, 676 patches):

- 0.49 s f64 plus 0.21 s bf16, including the head;
- so 30 layers come to about 7 s + 3 s;
- plus reading 3.34 GB with `pread`: ≈ 1–3 s cold, less from the page cache right after `nemo vision`.

**Plan on ≈ 10–15 s per 169-token image.**

**Memory:**

- **Reference process:** measured **peak RSS 0.96 GB** at real widths, the same for 1 and 2 layers. Weights are decoded one tensor at a time and freed per layer. The f64 working set is one layer's f32 weights (218 MB), one f64 weight cast (≤ 134 MB, the merger), activations (≈ 170 MB at 676 patches) and the merger/adapter weights.
- **Page cache:** the 3.34 GB of tower bytes read via `pread` stay in the page cache (file-backed, reclaimable).
- **`nemo vision` (Metal):** ≈ 3.3 GB resident tower + a 66 MB workspace at 169 tokens (REPORT-vision §6). It exits before the reference starts.

`tools/vision_parity_real.sh` runs each image as one lock-held process, so the two never overlap with another real-weight run.

## 6. Parent: real-weight commands

Prerequisites:

```
cd ~/nemo-engine-vparity                     # or wherever vision-parity is merged
make -f tests/diag.mk nemo                   # build/nemo
VPY=~/.hermes/cache/scratch/vparity/venv/bin/python
$VPY -I -c "import numpy, PIL, cv2; print('ok')"   # recreate the venv per §2 if this fails
```

All-in-one: images + lock + table, about 1–2 min total. Exit 0 = every row passes; the PIL-decoded JPEG row is informational:

```
tools/vision_parity_real.sh ~/nemo-engine/weights /tmp/vparity
#  -> one JSON row per image: verdict, rel_l2, cosine, worst_tok, bf16_floor, fp16_ok, nemo_encode_ms, ref_s
#  -> full summaries in /tmp/vparity/<image>.parity.json; images in /tmp/vparity/img/
#  env: BACKEND=cpu (cross-check, ~40 s per 169-token image), PHOTO=<your photo>, IMAGES="a.png b.jpg",
#       EXTRA="--dump-stages /tmp/vparity/st"
```

The same for one image, by hand:

```
tools/realrun_lock.sh build/nemo vision --weights-dir ~/nemo-engine/weights \
    --image /tmp/vparity/img/photo.png --out /tmp/emb.f32 --json --backend metal | tee /tmp/nemo_vision.txt
tools/realrun_lock.sh $VPY -I tools/vision_parity.py --weights-dir ~/nemo-engine/weights \
    --image /tmp/vparity/img/photo.png --nemo-emb /tmp/emb.f32 --nemo-json /tmp/nemo_vision.txt \
    --json-out /tmp/vparity/photo.parity.json
```

The image set written by `--make-test-images` (`tools/vision_parity_real.sh` does this itself):

| file | source | path exercised | tokens |
|---|---|---|---:|
| `photo.png` | `sips -s format png "/System/Library/Desktop Pictures/.thumbnails/Valley Light.heic"` (356×356); `--photo` / `PHOTO=` to use your own | real photo, the 169-token reference size | 169 |
| `photo.jpg` | PIL JPEG q92 of the photo | JPEG decoder: row `+sips` = tower, row `(PIL-decoded,info)` = decoder gap | 169 |
| `alpha.png` | the photo + a horizontal alpha ramp + a fully transparent band | RGBA composite over white | 169 |
| `wide_2400x300.png` | the photo resized to 2400×300 | non-square, > 1540 → downscale (`round` half to even) | 385 |
| `small_61x37.png` | the photo resized to 61×37 | non-multiple of 28 → upscale | 6 |
| `solid_28x28.png` | a solid colour | one token, degenerate statistics | 1 |

If a row fails, bisect:

```
$VPY -I tools/vision_parity.py --weights-dir ~/nemo-engine/weights --layers 1 --make-truncated-dir /tmp/w_l1
tools/realrun_lock.sh $VPY -I tools/vision_parity.py --weights-dir ~/nemo-engine/weights \
    --image /tmp/vparity/img/photo.png --layers 1 --nemo build/nemo --nemo-weights-dir /tmp/w_l1 \
    --dump-stages /tmp/vparity/st_l1
# then N = 15, 8, ... until the first failing layer; the dumps hold every intermediate stage
```

## 7. Gaps

- **FP8 / quantized vision tensors.** The reference decodes BF16 / F16 / F32 only. The engine accepts BF16 / F32 (`vision.cpp:176`), and dense int8 quantization never touches the tower. A checkpoint with FP8 vision tensors (+ `qscale`) is covered by neither; both report it as an error rather than silently mis-decoding.
- **Indexing: the `[IMG]` placement in chat is not covered.** The oracle checks the encoder output only. It does not check:
  - the template's `[IMG]` / `[IMG_BREAK]` / `[IMG_END]` id layout;
  - the `image_rows` row → position mapping (`offset + y·(Wt+1) + x`);
  - the prefill injection.

  Those need a token-id comparison against mistral-common `encode_chat_completion` with an image, plus a `chat --image` coherence check on real weights.
- **The bf16 emulation is approximate.** It rounds at op boundaries the way torch bf16 eager would. It does not reproduce vLLM's fused kernels (fused RMSNorm weight order, flash-attn tiling, merged QKV / gate-up GEMMs). `bf16_floor` is a scale, not a bitwise reproduction.
- **JPEG and other decoders.** The engine's ImageIO decode differs from PIL/libjpeg-turbo by up to ~4.5 levels (0.066 normalized), which costs 1.6–2.3e-2 embedding rel-L2 on random towers. tRNS-only transparency, CMYK, Lab, 16-bit gray and EXIF orientation (not applied by either) were not exercised on real weights; REPORT-vision §3.1 lists the semantics.
- **cv2.** The reference was checked against cv2 5.1.0 (arm64) and mistral-common 1.8.5. An x86 cv2 build (IPP/AVX) may differ in the last bit; the numpy fallback differs by ≤ 3.3e-4 of 255. Either effect is ~1e-6 after normalization.
- **GELU tanh vs erf** is resolvable only when the engine's rel-L2 is ≲ 5e-5 (§4).
- **Random-weight towers lack real ViT outlier features.** The real run's `activations` block (fp16 range) and `worst_rc` are the first places to look if Metal and CPU disagree.
- **One image per call.** Multi-image packing (`cu_seqlens` across images) is not modelled. The engine supports one image per conversation anyway.

## 8. Parent real-weight run (2026-12-18, Metal, this Mac)

Command: `tools/vision_parity_real.sh ~/nemo-engine/weights ~/.hermes/cache/scratch/vparity_real` (exit 0).

| image | tokens | rel-L2 engine vs reference | cosine | worst token rel-L2 | bf16 floor | encode ms | ref s | verdict |
|---|---|---|---|---|---|---|---|---|
| photo.png | 169 | 2.85e-5 | 0.9999999996 | 3.4e-4 | 0.139 | 160.8 | 8.1 | pass |
| photo.jpg + sips decode (same pixels as engine) | 169 | 9.37e-5 | 0.9999999956 | 1.74e-3 | 0.208 | 159.3 | 7.8 | pass |
| alpha.png | 169 | 1.18e-4 | 0.9999999930 | 1.71e-3 | 0.275 | 160.0 | 7.7 | pass |
| wide_2400x300.png | 385 | 1.32e-4 | 0.9999999913 | 5.62e-3 | 0.221 | 437.2 | 23.4 | pass |
| small_61x37.png | 6 | 1.87e-6 | 0.999999999998 | 3.7e-6 | 0.013 | 24.5 | 1.0 | pass |
| solid_28x28.png | 1 | 1.12e-6 | 0.999999999999 | 1.1e-6 | 0.0089 | 21.1 | 0.9 | pass |
| photo.jpg (PIL-decoded, informational) | 169 | 0.227 | 0.9747 | 2.31 | 0.199 | 159.8 | 7.7 | decoder_gap |

Findings:
- The engine's vision tower matches the independent float64 reference to rel-L2 1e-6–1.3e-4 — orders of magnitude below the bf16 floor (0.009–0.275), which is the expected separation for an f32-activation engine over bf16 weights. `fp16_range_ok` true on every image; grid matches tekken.json ({14, 1540, 2}).
- The only non-pass row is the informational PIL-decoded JPEG comparison: the embedding rel-L2 0.227 is the **Apple ImageIO vs libjpeg-turbo decoder gap**, not the tower (the `+sips` row decodes the same JPEG through ImageIO before both sides and passes at 9.4e-5). PNG paths are exact; JPEG-tower parity holds given the same decoder.
