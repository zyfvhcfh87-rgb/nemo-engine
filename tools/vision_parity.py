#!/usr/bin/env python3
"""vision_parity.py -- an independent Python reference for the nemo image encoder.

It checks `nemo vision` image embeddings against the reference equations at bf16-scale
tolerance (issue #5 follow-up). Nothing here is shared with the engine. The math is
transcribed from:

  * mistral-common 1.8.5 `tokens/tokenizers/image.py`: `_convert_to_rgb`, `_image_to_num_tokens`,
    `transform_image` (cv2 INTER_CUBIC) and `normalize` (CLIP mean/std);
  * vLLM `pixtral.py`: `pack_image_patches`, `VisionTransformer` (patch_conv, ln_pre,
    `precompute_freqs_cis_2d`, `apply_rotary_emb_vit`), `TransformerBlock` / `Attention` /
    `FeedForward`, `PatchMerger` / `get_sub_grids` (F.unfold) and `VisionLanguageAdapter`;
  * vLLM `mistral_large_5` (`ref_model.py`): the GELU `approximate` flag, the
    `pre_mm_projector_norm` eps taken from the text `norm_eps`, and the trainer name mapper
    (`mm_embeddings.` prefix, `vision_language_projection.{0,2}`).

The tower runs in NATURAL row-major patch order. The 2x2 merge is an explicit F.unfold gather
with the stored (unpermuted) merging weight. Attention is plain full softmax.

Requirements: numpy and Pillow. OpenCV (`opencv-python-headless`) is optional. Without it, a
numpy transcription of cv2's float INTER_CUBIC is used, and the JSON says which path ran
(`resize_path`). torch is not needed.

    uv venv --python python3.12 ~/.hermes/cache/scratch/vparity/venv
    VIRTUAL_ENV=~/.hermes/cache/scratch/vparity/venv uv pip install numpy pillow opencv-python-headless
    # (plain venv: python3 -m venv V && V/bin/pip install numpy pillow opencv-python-headless)

USAGE
  # compare against an embedding file written by `nemo vision --out`
  vision_parity.py --weights-dir W --image IMG --nemo-emb /tmp/emb.f32 [--nemo-json nemo_stdout.txt]

  # or let the script run nemo first (one process, e.g. under tools/realrun_lock.sh)
  vision_parity.py --weights-dir W --image IMG --nemo build/nemo --backend metal

  # reference only, with per-stage dumps (.npy) for isolating a mismatch
  vision_parity.py --weights-dir W --image IMG --dump-stages /tmp/stages [--dump-all-layers]

  # layer bisection: a symlinked weights dir whose params.json runs N vision layers
  vision_parity.py --weights-dir W --layers 4 --make-truncated-dir /tmp/w4
  build/nemo vision --weights-dir /tmp/w4 --image IMG --out /tmp/e4.f32 --json
  vision_parity.py --weights-dir W --image IMG --layers 4 --nemo-emb /tmp/e4.f32

  # JPEG: decode the way the engine does (Apple ImageIO via sips) to isolate the tower
  vision_parity.py --weights-dir W --image photo.jpg --nemo build/nemo --sips

  # self-test on the repo's synthetic vision mini-model (never real weights)
  vision_parity.py --self-test [--nemo build/nemo] [--synth-dir build/vparity/synth] [--real-dims]

  # helpers: the suggested real-run image set; FLOPs / memory / runtime estimate at real dims
  vision_parity.py --make-test-images /tmp/vparity/img [--photo SRC]
  vision_parity.py --estimate [--grid 13x13]
  # the whole real-weight run (lock, images, table): tools/vision_parity_real.sh

PRECISION
  --precision f64 (default) runs the reference in float64 on the exact BF16 weights; this is
  the "true math" oracle. f32 is about 3x faster. bf16 approximately emulates a bf16 torch/vLLM
  run (activations rounded to bf16 after every op).
  Unless --no-bf16-floor is given, the bf16 emulation also runs alongside. `bf16_floor` reports
  its distance from the primary run: that is the noise floor of a bf16 reference stack.
  `compare.vs_bf16_floor` is the engine's distance divided by that floor; values well below 1
  mean the engine is closer to exact math than a bf16 torch run is.

OUTPUT
  Progress goes to stderr. One JSON summary goes to stdout as the last line. Main keys: grid,
  resize_path, decoder, precision, compare {rel_l2, cosine, max_abs, mean_abs, token_rel_l2
  {worst, worst_index, worst_rc, median, p95}, vs_bf16_floor}, bf16_floor, activations (max
  |x| at every projection input, fp16_range_ok), reference, nemo, verdict.
  verdict: pass | FAIL | shape_mismatch | grid_mismatch | nemo_nonfinite | reference_only | error.
  --tol defaults to 1e-3 against the f64/f32 reference, and to 3e-2 for --precision bf16.
  Exit codes: 0 = pass (or no comparison requested); 1 = rel-L2 > --tol or non-finite values;
  2 = usage/setup error; 3 = embedding file shape or grid disagrees with the reference.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

try:
    import numpy as np
except ImportError:  # pragma: no cover -- reported in main() so that --help still works
    np = None

# mistral-common image.py:80-81
DATASET_MEAN = (0.48145466, 0.4578275, 0.40821073)  # RGB
DATASET_STD = (0.26862954, 0.26130258, 0.27577711)  # RGB
FP16_MAX = 65504.0
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# negative controls (--inject): plausible implementation bugs, applied to the reference
INJECTIONS = ("merge_concat", "merge_kswap", "rope_swap", "rope_neox", "gelu_flip", "no_pre_mm_norm", "patch_hwc")
# checkpoint vision dims (REPORT-vision.md §6 / the vision task facts), used by --estimate without --weights-dir
REAL_DIMS = dict(hidden=2048, layers=30, heads=16, intermediate=6144, patch=14, merge=2, text_dim=3072)


class SetupError(Exception):
    pass


def log(msg: str) -> None:
    if not QUIET:
        sys.stderr.write(msg + "\n")
        sys.stderr.flush()


QUIET = False

# =====================================================================================
# weights: manifest.json + params.json, byte-range reads (no whole-file mapping)
# =====================================================================================


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def bf16_round(a) -> np.ndarray:
    """Round float32 to the nearest bf16 (ties to even); the result is returned as float32."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    u = a.view(np.uint32)
    r = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return r.view(np.float32)


class Weights:
    """Reads single tensors from the native layout (`manifest.json` {f, off, n, dt, shape})."""

    def __init__(self, wdir: str):
        self.dir = wdir
        mp = os.path.join(wdir, "manifest.json")
        if not os.path.isfile(mp):
            raise SetupError(f"no manifest.json in {wdir}")
        with open(mp) as f:
            man = json.load(f)
        self.model = str(man.get("model", ""))
        self.files = man.get("files", {})
        self.tensors = man["tensors"]
        self.bytes_read = 0
        self._fds: dict[str, int] = {}

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()

    def find(self, name: str):
        """Look up a tensor name, also trying the raw trainer names.

        ref_model.py _trainer_vision_mapper: raw checkpoints carry an `mm_embeddings.` prefix and
        name the adapter `vision_language_projection.{0,2}`.
        """
        cands = [name, "mm_embeddings." + name]
        for now, raw in (("vision_language_adapter.w_in.", "vision_language_projection.0."),
                         ("vision_language_adapter.w_out.", "vision_language_projection.2.")):
            if name.startswith(now):
                alt = raw + name[len(now):]
                cands += [alt, "mm_embeddings." + alt]
        for c in cands:
            if c in self.tensors:
                return c, self.tensors[c]
        return None

    def has(self, name: str) -> bool:
        return self.find(name) is not None

    def get(self, name: str, shape=None) -> np.ndarray:
        """Return one tensor exactly decoded to float32 (BF16 / F16 / F32)."""
        hit = self.find(name)
        if hit is None:
            raise SetupError(f"tensor {name} missing from the manifest")
        key, m = hit
        dt = m["dt"]
        size = {"BF16": 2, "F16": 2, "F32": 4}.get(dt)
        if size is None:
            raise SetupError(f"{key}: dtype {dt} not supported by the reference (BF16/F16/F32)")
        numel = int(np.prod(m["shape"])) if m["shape"] else 1
        n, off = int(m["n"]), int(m["off"])
        if n != numel * size:
            raise SetupError(f"{key}: manifest n={n} != numel*{size}={numel * size}")
        if shape is not None and list(m["shape"]) != list(shape):
            raise SetupError(f"{key}: shape {m['shape']} != expected {list(shape)}")
        fname = self.files.get(m["f"], m["f"] + ".bin")
        path = os.path.join(self.dir, fname)
        fd = self._fds.get(path)
        if fd is None:
            fd = self._fds[path] = os.open(path, os.O_RDONLY)
        chunks, got = [], 0
        while got < n:
            b = os.pread(fd, n - got, off + got)
            if not b:
                raise SetupError(f"{key}: short read from {path} at {off + got}")
            chunks.append(b)
            got += len(b)
        buf = b"".join(chunks) if len(chunks) > 1 else chunks[0]
        self.bytes_read += n
        if dt == "BF16":
            a = bf16_to_f32(np.frombuffer(buf, dtype="<u2"))
        elif dt == "F16":
            a = np.frombuffer(buf, dtype="<f2").astype(np.float32)
        else:
            a = np.frombuffer(buf, dtype="<f4").astype(np.float32)
        return a.reshape(m["shape"])

    def get_opt(self, name: str):
        return self.get(name) if self.has(name) else None


class VisionCfg:
    """params.json `vision_encoder` (VisionEncoderArgs) + text `dim` / `norm_eps`."""

    def __init__(self, params: dict):
        v = params.get("vision_encoder")
        if not isinstance(v, dict):
            raise SetupError("params.json has no vision_encoder block (text-only checkpoint)")
        self.raw = v
        self.hidden = int(v["hidden_size"])
        self.layers = int(v["num_hidden_layers"])
        self.heads = int(v["num_attention_heads"])
        self.intermediate = int(v["intermediate_size"])
        self.channels = int(v.get("num_channels", 3))
        self.patch = int(v["patch_size"])
        self.image_size = int(v.get("image_size", 0))
        self.max_image_size = int(v.get("max_image_size") or self.image_size)
        self.rope_theta = float(v.get("rope_theta", 10000.0))
        self.projector = str(v.get("mm_projector_id", "") or "")
        self.merge = int(v.get("spatial_merge_size", 1)) if self.projector == "patch_merge" else 1
        self.pre_mm_norm = bool(v.get("add_pre_mm_projector_layer_norm", False))
        self.adapter_bias = bool(v.get("adapter_bias", True))
        self.gelu_tanh = bool(v.get("projector_gelu_tanh_approximate", False))
        self.text_dim = int(params["dim"])
        # ref_model.py:1248-1252: pre_mm_projector_norm.variance_epsilon = text rms_norm_eps
        self.pre_mm_eps = float(params.get("norm_eps", 1e-5))
        if self.hidden % self.heads:
            raise SetupError("vision hidden_size not divisible by num_attention_heads")
        self.head_dim = self.hidden // self.heads
        if self.head_dim % 4:
            raise SetupError("vision head_dim must be a multiple of 4 (2D RoPE)")
        if self.channels != 3:
            raise SetupError("vision num_channels != 3")
        if self.projector not in ("", "patch_merge"):
            raise SetupError(f"mm_projector_id {self.projector!r} not covered by this reference")

    def summary(self) -> dict:
        return dict(hidden=self.hidden, layers=self.layers, heads=self.heads, head_dim=self.head_dim,
                    intermediate=self.intermediate, patch=self.patch, merge=self.merge,
                    max_image_size=self.max_image_size, rope_theta=self.rope_theta,
                    pre_mm_norm=self.pre_mm_norm, pre_mm_eps=self.pre_mm_eps, adapter_bias=self.adapter_bias,
                    gelu_tanh=self.gelu_tanh, text_dim=self.text_dim)


def load_params(wdir: str) -> dict:
    p = os.path.join(wdir, "params.json")
    if not os.path.isfile(p):
        raise SetupError(f"no params.json in {wdir}")
    with open(p) as f:
        return json.load(f)


def tekken_image_config(path: str):
    """The tokenizer's ImageConfig, as mistral-common reads it (tekken.json `image`, or the legacy
    `multimodal` key). Returns None if the file or the block is absent."""
    if not path or not os.path.isfile(path):
        return None
    with open(path) as f:
        t = json.load(f)
    blk = t.get("image") or t.get("multimodal")
    if not isinstance(blk, dict):
        return None
    try:
        return dict(patch=int(blk["image_patch_size"]), max_image_size=int(blk["max_image_size"]),
                    merge=int(blk.get("spatial_merge_size", 1)))
    except (KeyError, TypeError, ValueError) as e:
        raise SetupError(f"{path}: unreadable image config {blk!r} ({e}); pass --no-tekken to use params.json")


# =====================================================================================
# preprocessing (mistral-common image.py:107-217, vLLM pack_image_patches)
# =====================================================================================


def need_pil():
    try:
        from PIL import Image  # noqa: F401
        return Image
    except ImportError:
        raise SetupError("Pillow is required (pip install pillow; see --help for the venv command)")


def have_cv2():
    try:
        import cv2
        return cv2
    except ImportError:
        return None


def mc_convert_to_rgb(image):
    """image.py:107-118 verbatim."""
    Image = need_pil()
    if image.mode == "RGB":
        return image
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    white_bg = Image.new("RGBA", image.size, "WHITE")
    white_bg.paste(image, (0, 0), image)
    return white_bg.convert("RGB")


def mc_num_tokens(w: int, h: int, patch: int, max_size: int, merge: int):
    """image.py:182-195 (_image_to_num_tokens): Python round() is half-to-even."""
    ratio = max(h / max_size, w / max_size)
    if ratio > 1:
        w = round(w / ratio)
        h = round(h / ratio)
    wt = (w - 1) // (patch * merge) + 1
    ht = (h - 1) // (patch * merge) + 1
    if wt <= 0 or ht <= 0:
        raise SetupError(f"degenerate image grid ({wt}x{ht}); mistral-common would assert")
    return wt, ht


def cubic_coeffs(x: np.ndarray) -> np.ndarray:
    """cv2 interpolateCubic (A = -0.75), evaluated in float32 like cv2."""
    x = x.astype(np.float32)
    A = np.float32(-0.75)
    c0 = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A
    c1 = ((A + 2) * x - (A + 3)) * x * x + 1
    c2 = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1
    c3 = 1 - c0 - c1 - c2
    return np.stack([c0, c1, c2, c3], axis=1).astype(np.float32)


def _axis_taps(dst: int, src: int):
    # cv2 resize: inv_scale = (double)dst/src; scale = 1/inv_scale; fx = (float)((dx+0.5)*scale - 0.5)
    scale = 1.0 / (float(dst) / float(src))
    fx = ((np.arange(dst, dtype=np.float64) + 0.5) * scale - 0.5).astype(np.float32)
    sx = np.floor(fx).astype(np.int64)
    frac = (fx - sx.astype(np.float32)).astype(np.float32)
    idx = np.clip(sx[:, None] + np.arange(-1, 3)[None, :], 0, src - 1)  # BORDER_REPLICATE
    return idx, cubic_coeffs(frac)


def resize_bicubic_np(img: np.ndarray, dw: int, dh: int) -> np.ndarray:
    """A numpy transcription of cv2.resize(float32 HxWxC, (dw, dh), INTER_CUBIC).

    This is the generic float path: Keys cubic (A = -0.75), half-pixel centres, replicate border,
    horizontal pass then vertical pass, float32 accumulation, and a plain copy when the size is
    unchanged. It is used only when OpenCV is missing. It agrees with cv2 to f32 rounding (the
    self-test measures the gap).
    """
    H, W = img.shape[:2]
    if (dw, dh) == (W, H):
        return img.astype(np.float32).copy()
    img = img.astype(np.float32)
    xi, xc = _axis_taps(dw, W)
    yi, yc = _axis_taps(dh, H)
    # horizontal: ((S0 a0 + S1 a1) + S2 a2) + S3 a3
    hz = img[:, xi[:, 0], :] * xc[None, :, 0, None]
    for k in range(1, 4):
        hz = hz + img[:, xi[:, k], :] * xc[None, :, k, None]
    out = hz[yi[:, 0], :, :] * yc[:, 0, None, None]
    for k in range(1, 4):
        out = out + hz[yi[:, k], :, :] * yc[:, k, None, None]
    return out.astype(np.float32)


def mc_normalize(np_image: np.ndarray) -> np.ndarray:
    """image.py:121-143 verbatim. A float32 input stays float32 through /255.0; the mean/std tuples
    then promote to float64. Returns CHW float64."""
    np_image = np_image / 255.0
    assert len(np_image.shape) == 3
    np_image = (np_image - DATASET_MEAN) / DATASET_STD
    return np_image.transpose(2, 0, 1)


def pack_patches(chw: np.ndarray, p: int):
    """vLLM pack_image_patches: a row-major patch grid, each patch flattened as (C, ph, pw)."""
    C, Hh, Ww = chw.shape
    rows, cols = Hh // p, Ww // p
    src = chw[:, : rows * p, : cols * p].reshape(C, rows, p, cols, p).transpose(1, 3, 0, 2, 4)
    return np.ascontiguousarray(src.reshape(rows * cols, C * p * p)), rows, cols


def preprocess(path: str, patch: int, max_size: int, merge: int, resize: str = "auto", sips: bool = False):
    """Image path -> (patches [rows*cols, 3*p*p] float64, info). This is MC ImageEncoder.__call__
    followed by vLLM pack_image_patches."""
    Image = need_pil()
    src = path
    tmpdir = None
    if sips:  # decode with Apple ImageIO (the engine's decoder) via sips -> PNG, then PIL
        tmpdir = tempfile.mkdtemp(prefix="vparity_sips_")
        src = os.path.join(tmpdir, "decoded.png")
        r = subprocess.run(["sips", "-s", "format", "png", path, "--out", src], capture_output=True, text=True)
        if r.returncode != 0 or not os.path.isfile(src):
            raise SetupError(f"sips failed: {r.stderr.strip()}")
    try:
        im = Image.open(src)
        mode = im.mode
        w, h = im.size
        wt, ht = mc_num_tokens(w, h, patch, max_size, merge)
        new_size = (wt * patch * merge, ht * patch * merge)
        rgb = np.array(mc_convert_to_rgb(im), dtype=np.float32)
    finally:
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)
    cv2 = have_cv2() if resize in ("auto", "cv2") else None
    if resize == "cv2" and cv2 is None:
        raise SetupError("--resize cv2 requested but OpenCV is not importable")
    if cv2 is not None:
        rs = cv2.resize(rgb, new_size, interpolation=cv2.INTER_CUBIC)
        rpath = f"cv2 {cv2.__version__} INTER_CUBIC"
    else:
        rs = resize_bicubic_np(rgb, new_size[0], new_size[1])
        rpath = "numpy cv2-transcription (OpenCV not importable)"
    chw = mc_normalize(rs)
    patches, rows, cols = pack_patches(chw, patch)
    info = dict(image=path, image_size=[w, h], mode=mode, width_tokens=wt, height_tokens=ht, tokens=wt * ht,
                resized_width=new_size[0], resized_height=new_size[1], patch_rows=rows, patch_cols=cols,
                resize_path=rpath, decoder="ImageIO via sips -> PNG -> PIL" if sips else "PIL")
    return patches, info


# =====================================================================================
# the reference tower (ref_pixtral.py VisionTransformer -> PatchMerger -> adapter)
# =====================================================================================


class Prec:
    """f64 / f32: exact math at that width. bf16: approximately emulates a bf16 torch run. Every op's
    output is rounded to bf16; matmuls, norms, softmax and activations run in f32 inside."""

    def __init__(self, name: str):
        if name not in ("f64", "f32", "bf16"):
            raise SetupError(f"precision {name!r}: want f64, f32 or bf16")
        self.name = name
        self.acc = np.float64 if name == "f64" else np.float32

    def r(self, a):
        return bf16_round(a) if self.name == "bf16" else np.asarray(a, dtype=self.acc)

    def w(self, a):
        return a if a is None else a.astype(self.acc, copy=False)

    def __repr__(self):
        return self.name


def linear(p: Prec, x, W, b=None):
    y = x.astype(p.acc, copy=False) @ p.w(W).T
    if b is not None:
        y = y + p.w(b)
    return p.r(y)


def rmsnorm(p: Prec, x, w, eps: float):
    xf = x.astype(p.acc, copy=False)
    var = np.mean(xf * xf, axis=-1, keepdims=True)
    return p.r(xf / np.sqrt(var + p.acc(eps)) * p.w(w))


def rope_tables(p: Prec, cfg: VisionCfg, pos_r: np.ndarray, pos_c: np.ndarray, inject=()):
    """precompute_freqs_cis_2d (ref_pixtral.py:964-988), gathered at each patch's (row, col).

    freqs[i] = theta^(-2i/hd), i < hd/2. Complex entry k < hd/4 is row * freqs[2k], and entry
    hd/4 + k is col * freqs[2k+1]. The f32 / bf16 runs build the table in float32 like torch;
    f64 builds it in float64.
    """
    hd = cfg.head_dim
    if p.name == "f64":
        freqs = 1.0 / (cfg.rope_theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
        fr, fc = pos_r.astype(np.float64), pos_c.astype(np.float64)
    else:
        f32 = np.float32
        freqs = (f32(1.0) / (f32(cfg.rope_theta) ** (np.arange(0, hd, 2).astype(f32) / f32(hd)))).astype(f32)
        fr, fc = pos_r.astype(f32), pos_c.astype(f32)
    if "rope_swap" in inject:
        fr, fc = fc, fr
    ang = np.concatenate([np.outer(fr, freqs[::2]), np.outer(fc, freqs[1::2])], axis=1).astype(p.acc)
    return np.cos(ang), np.sin(ang)


def apply_rope(p: Prec, x, tab, heads: int, hd: int, inject=()):
    """apply_rotary_emb_vit: consecutive (even, odd) pairs viewed as complex, times freqs_cis."""
    cos, sin = tab
    N = x.shape[0]
    xf = x.astype(p.acc, copy=False).reshape(N, heads, hd)
    if "rope_neox" in inject:  # negative control: rotate (i, i + hd/2) halves instead of pairs
        x0, x1 = xf[..., : hd // 2], xf[..., hd // 2:]
        c, s = cos[:, None, :], sin[:, None, :]
        return p.r(np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1).reshape(N, heads * hd))
    xr = xf.reshape(N, heads, hd // 2, 2)
    x0, x1 = xr[..., 0], xr[..., 1]
    c, s = cos[:, None, :], sin[:, None, :]
    return p.r(np.stack([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1).reshape(N, heads * hd))


def attention(p: Prec, q, k, v, heads: int, hd: int, chunk: int = 1024):
    """Full bidirectional softmax(q k^T / sqrt(hd)) v per head: no mask, no bias. Query blocks of
    `chunk` rows bound the score memory."""
    N = q.shape[0]
    q = q.astype(p.acc, copy=False).reshape(N, heads, hd)
    k = k.astype(p.acc, copy=False).reshape(N, heads, hd)
    v = v.astype(p.acc, copy=False).reshape(N, heads, hd)
    scale = 1.0 / math.sqrt(hd)
    out = np.empty((N, heads, hd), dtype=p.acc)
    for h in range(heads):
        kh = np.ascontiguousarray(k[:, h, :])
        vh = np.ascontiguousarray(v[:, h, :])
        for i0 in range(0, N, chunk):
            i1 = min(N, i0 + chunk)
            s = (q[i0:i1, h, :] @ kh.T) * scale
            s = s - s.max(axis=1, keepdims=True)
            e = np.exp(s)
            l = e.sum(axis=1, keepdims=True)
            pv = (bf16_round(e) if p.name == "bf16" else e) @ vh  # flash-attn feeds P as bf16 to P.V
            out[i0:i1, h, :] = pv / l
    return p.r(out.reshape(N, heads * hd))


def silu(x):
    with np.errstate(over="ignore"):
        return x / (1 + np.exp(-x))


def gelu(p: Prec, x, tanh_approx: bool):
    xf = x.astype(p.acc, copy=False)
    if tanh_approx:
        y = 0.5 * xf * (1 + np.tanh(math.sqrt(2.0 / math.pi) * (xf + 0.044715 * xf * xf * xf)))
    else:
        erf = np.vectorize(math.erf, otypes=[np.float64])
        y = 0.5 * xf * (1 + erf(xf.astype(np.float64) / math.sqrt(2.0)).astype(p.acc))
    return p.r(y)


def unfold_merge(y: np.ndarray, rows: int, cols: int, s: int, inject=()) -> np.ndarray:
    """PatchMerger.permute / get_sub_grids (ref_pixtral.py:1466-1522), written as an explicit
    F.unfold.

    The tokens are viewed as an image [d, rows, cols]. F.unfold(kernel s, stride s) gives
    [d*s*s, L]: row c*s*s + ki*s + kj, column l = bi*(cols/s) + bj, value
    img[c, bi*s + ki, bj*s + kj]. `.view(-1, L).t()` then makes it [L, d*s*s].
    """
    N, d = y.shape
    if rows % s or cols % s:
        raise SetupError(f"patch grid {rows}x{cols} not a multiple of the merge size {s}")
    img = y.reshape(rows, cols, d).transpose(2, 0, 1)  # .view(h, w, d).permute(2, 0, 1)
    br, bc = rows // s, cols // s
    L = br * bc
    if "merge_concat" in inject:  # negative control: concatenate the s*s patch vectors (j-major)
        blocks = y.reshape(br, s, bc, s, d).transpose(0, 2, 1, 3, 4)
        return np.ascontiguousarray(blocks.reshape(L, s * s * d))
    unfolded = np.empty((d * s * s, L), dtype=y.dtype)
    ch = np.arange(d) * (s * s)
    for ki in range(s):
        for kj in range(s):
            j = kj * s + ki if "merge_kswap" in inject else ki * s + kj  # negative control: column-major j
            unfolded[ch + j, :] = img[:, ki::s, kj::s][:, :br, :bc].reshape(d, L)
    return np.ascontiguousarray(unfolded.T)


def merge_by_index(y: np.ndarray, rows: int, cols: int, s: int) -> np.ndarray:
    """The second reference formulation (_make_merge_indices + _merge_patches_by_index,
    ref_pixtral.py:179-201). The self-test checks it against unfold_merge."""
    grid = np.arange(rows * cols).reshape(rows // s, s, cols // s, s)
    idx = grid.transpose(0, 2, 1, 3).reshape(-1, s * s)
    merged = y[idx]  # [L, s*s, d]
    return np.ascontiguousarray(merged.transpose(0, 2, 1).reshape(idx.shape[0], -1))


LAYER_TENSORS = ("attention_norm", "attention.wq", "attention.wk", "attention.wv", "attention.wo",
                 "ffn_norm", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3")


class Tracker:
    """The max |activation| at each projection input of the primary run. The engine's Metal
    tensor-unit route feeds projection inputs as fp16 hi + lo, which needs |x| < 65504."""

    def __init__(self):
        self.m: dict[str, float] = {}
        self.where: dict[str, str] = {}

    def __call__(self, key: str, a, where: str = ""):
        v = float(np.max(np.abs(a))) if a.size else 0.0
        if v > self.m.get(key, -1.0):
            self.m[key] = v
            self.where[key] = where

    def report(self) -> dict:
        proj = {k: v for k, v in self.m.items() if k.startswith("in_")}
        return dict(max_abs={k: float(f"{v:.6g}") for k, v in self.m.items()}, at=self.where,
                    fp16_range_ok=all(v < FP16_MAX for v in proj.values()))


def block(p: Prec, x, lw: dict, tab, cfg: VisionCfg, chunk: int, track, where: str, inject=()):
    """TransformerBlock.forward (ref_pixtral.py:1192-1210), pre-norm, eps 1e-5."""
    H, nh, hd = cfg.hidden, cfg.heads, cfg.head_dim
    xn = rmsnorm(p, x, lw["attention_norm"], 1e-5)
    track and track("in_wqkv", xn, where)
    q = linear(p, xn, lw["attention.wq"])
    k = linear(p, xn, lw["attention.wk"])
    v = linear(p, xn, lw["attention.wv"])
    q = apply_rope(p, q, tab, nh, hd, inject)
    k = apply_rope(p, k, tab, nh, hd, inject)
    a = attention(p, q, k, v, nh, hd, chunk)
    track and track("in_wo", a, where)
    h = p.r(x + linear(p, a, lw["attention.wo"]))
    xn = rmsnorm(p, h, lw["ffn_norm"], 1e-5)
    track and track("in_w13", xn, where)
    g = linear(p, xn, lw["feed_forward.w1"])  # gate_up_proj shard 0 = w1 (silu), shard 1 = w3
    u = linear(p, xn, lw["feed_forward.w3"])
    act = p.r(silu(g.astype(p.acc)) * u.astype(p.acc))
    track and track("in_w2", act, where)
    out = p.r(h + linear(p, act, lw["feed_forward.w2"]))
    track and track("residual", out, where)
    return out


def run_reference(W: Weights, cfg: VisionCfg, patches: np.ndarray, rows: int, cols: int, precs, *,
                  n_layers=None, chunk=1024, inject=(), dump=None, dump_all=False, track=None, order=None):
    """Run the tower + merger + adapter for every precision in `precs`, in lockstep (each tensor is
    read once). Returns {prec_name: [tokens, text_dim] float64}.

    `order` (self-test only) runs the transformer body on a permutation of the patch order. Each
    patch keeps its own (row, col) RoPE position, and the natural order is restored before the
    merger.
    """
    H, P = cfg.hidden, cfg.patch
    L = cfg.layers if n_layers is None else n_layers
    if not 0 <= L <= cfg.layers:
        raise SetupError(f"--layers {L} outside 0..{cfg.layers}")
    N = rows * cols
    pos_r = np.repeat(np.arange(rows), cols)  # vLLM _patch_grid_positions: np.indices((h, w))
    pos_c = np.tile(np.arange(cols), rows)
    if order is not None:
        pos_r, pos_c, patches = pos_r[order], pos_c[order], patches[order]
    primary = precs[0]
    t0 = time.time()

    def dumpit(name, a):
        if dump:
            np.save(os.path.join(dump, name + ".npy"), np.asarray(a, dtype=np.float32))

    dumpit("00_patches", patches)
    Wpc = W.get("vision_encoder.patch_conv.weight", [H, cfg.channels, P, P]).reshape(H, -1)
    if "patch_hwc" in inject:  # negative control: flatten patches as (ph, pw, C)
        Wpc = Wpc.reshape(H, cfg.channels, P, P).transpose(0, 2, 3, 1).reshape(H, -1)
    xs = {p.name: linear(p, p.r(patches), Wpc) for p in precs}  # stride-p conv, no bias == linear
    del Wpc
    dumpit("01_patch_embed", xs[primary.name])
    w = W.get("vision_encoder.ln_pre.weight", [H])
    xs = {p.name: rmsnorm(p, xs[p.name], w, 1e-5) for p in precs}
    dumpit("02_ln_pre", xs[primary.name])
    tabs = {p.name: rope_tables(p, cfg, pos_r, pos_c, inject) for p in precs}
    for li in range(L):
        b = f"vision_encoder.transformer.layers.{li}."
        lw = {t: W.get(b + t + ".weight") for t in LAYER_TENSORS}
        for p in precs:
            xs[p.name] = block(p, xs[p.name], lw, tabs[p.name], cfg, chunk, track if p is primary else None,
                               f"layer {li}", inject)
        del lw
        if dump and (dump_all or li in (0, L - 1)):
            dumpit(f"03_layer{li:02d}", xs[primary.name])
        log(f"  layer {li + 1}/{L} done ({time.time() - t0:.1f}s)")
    if order is not None:
        inv = np.argsort(order)
        xs = {k: v[inv] for k, v in xs.items()}
    dumpit("04_tower_out", xs[primary.name])
    if cfg.pre_mm_norm:
        w = W.get("pre_mm_projector_norm.weight", [H])
        if "no_pre_mm_norm" not in inject:
            xs = {p.name: rmsnorm(p, xs[p.name], w, cfg.pre_mm_eps) for p in precs}
        dumpit("05_pre_mm_norm", xs[primary.name])
    if cfg.projector == "patch_merge":  # PatchMerger exists iff mm_projector_id == PATCH_MERGE (any s)
        s = cfg.merge
        Wm = W.get("patch_merger.merging_layer.weight", [H, H * s * s])
        merged = {}
        for p in precs:
            v = unfold_merge(xs[p.name], rows, cols, s, inject)
            track and p is primary and track("in_merger", v, "merger")
            merged[p.name] = linear(p, v, Wm)
        xs = merged
        del Wm
        dumpit("06_merged", xs[primary.name])
    T = cfg.text_dim
    w_in = W.get("vision_language_adapter.w_in.weight", [T, H])
    b_in = W.get_opt("vision_language_adapter.w_in.bias") if cfg.adapter_bias else None
    w_out = W.get("vision_language_adapter.w_out.weight", [T, T])
    b_out = W.get_opt("vision_language_adapter.w_out.bias") if cfg.adapter_bias else None
    tanh = cfg.gelu_tanh != ("gelu_flip" in inject)
    out = {}
    for p in precs:
        track and p is primary and track("in_w_in", xs[p.name], "adapter")
        hdn = gelu(p, linear(p, xs[p.name], w_in, b_in), tanh)
        track and p is primary and track("in_w_out", hdn, "adapter")
        if p is primary:
            dumpit("07_adapter_hidden", hdn)
        out[p.name] = linear(p, hdn, w_out, b_out).astype(np.float64)
    dumpit("08_adapter_out", out[primary.name])
    log(f"  reference ({'+'.join(p.name for p in precs)}, {L} layers, {N} patches) in {time.time() - t0:.1f}s")
    return out


# =====================================================================================
# comparison
# =====================================================================================


def compare(ref: np.ndarray, got: np.ndarray, width_tokens: int) -> dict:
    ref = ref.astype(np.float64)
    got = got.astype(np.float64)
    d = got - ref
    nr = float(np.linalg.norm(ref))
    ng = float(np.linalg.norm(got))
    tok_ref = np.linalg.norm(ref, axis=1)
    tok_rel = np.linalg.norm(d, axis=1) / np.maximum(tok_ref, 1e-300)
    tok_cos = np.sum(ref * got, axis=1) / np.maximum(tok_ref * np.linalg.norm(got, axis=1), 1e-300)
    wi = int(np.argmax(tok_rel))
    return dict(
        rel_l2=float(np.linalg.norm(d) / max(nr, 1e-300)),
        cosine=float(np.sum(ref * got) / max(nr * ng, 1e-300)),
        max_abs=float(np.max(np.abs(d))),
        mean_abs=float(np.mean(np.abs(d))),
        ref_rms=float(np.sqrt(np.mean(ref * ref))),
        ref_max_abs=float(np.max(np.abs(ref))),
        token_rel_l2=dict(worst=float(tok_rel[wi]), worst_index=wi, worst_rc=[wi // width_tokens, wi % width_tokens],
                          median=float(np.median(tok_rel)), p95=float(np.percentile(tok_rel, 95))),
        token_cosine_min=float(np.min(tok_cos)),
    )


def fmt_cmp(c: dict) -> str:
    t = c["token_rel_l2"]
    return (f"rel-L2 {c['rel_l2']:.3e}  cos {c['cosine']:.9f}  max|d| {c['max_abs']:.3e}  "
            f"worst token {t['worst_index']} {t['worst_rc']} rel {t['worst']:.3e}")


def run_nemo(nemo: str, wdir: str, image: str, out: str, backend: str, extra=()) -> dict:
    cmd = [nemo, "vision", "--weights-dir", wdir, "--image", image, "--out", out, "--json", "--backend", backend, *extra]
    log("  $ " + " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    lines = [ln for ln in r.stdout.strip().splitlines() if ln.strip()]
    js = None
    if lines:
        try:
            js = json.loads(lines[-1])
        except json.JSONDecodeError:
            js = None
    if r.returncode != 0 or js is None or js.get("status") != "ok":
        raise SetupError(f"nemo vision failed (rc {r.returncode}): {(lines[-1] if lines else '')} {r.stderr.strip()[-400:]}")
    return js


def read_nemo_json(path: str) -> dict:
    with open(path) as f:
        lines = [ln for ln in f.read().strip().splitlines() if ln.strip()]
    return json.loads(lines[-1])


def make_truncated_dir(wdir: str, out: str, layers: int) -> dict:
    """Make a directory of symlinks to every entry of `wdir`, except params.json, which is
    rewritten with vision_encoder.num_hidden_layers = `layers`. No weight bytes are read or copied.
    `nemo vision` on it then runs the first `layers` blocks plus the full head; compare it with
    `--layers N`."""
    params = load_params(wdir)
    cfg = VisionCfg(params)
    if not 1 <= layers <= cfg.layers:
        raise SetupError(f"--layers must be in 1..{cfg.layers} for a truncated dir (the engine rejects 0)")
    if os.path.abspath(out) == os.path.abspath(wdir):
        raise SetupError("--make-truncated-dir must differ from --weights-dir")
    os.makedirs(out, exist_ok=True)
    for name in os.listdir(wdir):
        if name == "params.json":
            continue
        dst = os.path.join(out, name)
        if os.path.islink(dst):
            os.remove(dst)
        elif os.path.exists(dst):
            raise SetupError(f"{dst} exists and is not a symlink; refusing to overwrite")
        os.symlink(os.path.abspath(os.path.join(wdir, name)), dst)
    params["vision_encoder"]["num_hidden_layers"] = layers
    with open(os.path.join(out, "params.json"), "w") as f:
        json.dump(params, f)
    return dict(truncated_dir=out, layers=layers, of=cfg.layers)


# =====================================================================================
# main
# =====================================================================================


def main_run(a) -> int:
    t_start = time.time()
    params = load_params(a.weights_dir)
    cfg = VisionCfg(params)
    tk_path = None if a.no_tekken else (a.tekken or os.path.join(a.weights_dir, "tekken.json"))
    tk = tekken_image_config(tk_path) if tk_path else None
    grid_cfg = dict(patch=cfg.patch, max_image_size=cfg.max_image_size, merge=cfg.merge)
    notes = []
    if tk is not None:
        if tk != grid_cfg:
            notes.append(f"tekken.json image config {tk} != params.json {grid_cfg}; the reference uses tekken's "
                         f"(what mistral-common uses), the engine uses params.json")
        grid_cfg = tk
    if a.max_image_size:
        grid_cfg["max_image_size"] = a.max_image_size
    if grid_cfg["patch"] != cfg.patch:
        raise SetupError(f"tokenizer patch size {grid_cfg['patch']} != vision patch_size {cfg.patch}")
    patches, info = preprocess(a.image, grid_cfg["patch"], grid_cfg["max_image_size"], grid_cfg["merge"],
                               a.resize, a.sips)
    log(f"vision_parity: {a.image} {info['image_size'][0]}x{info['image_size'][1]} {info['mode']} -> "
        f"{info['width_tokens']}x{info['height_tokens']} tokens ({info['patch_rows']}x{info['patch_cols']} patches), "
        f"{info['resize_path']}")
    if a.max_tokens and info["tokens"] > a.max_tokens:
        raise SetupError(f"image gives {info['tokens']} tokens > --max-tokens {a.max_tokens} "
                         f"({info['patch_rows'] * info['patch_cols']} patches); pass --max-tokens 0 to allow")
    summary = dict(tool="vision_parity", image=a.image, grid=info, grid_config=grid_cfg, vision=cfg.summary(),
                   resize_path=info["resize_path"], decoder=info["decoder"], precision=a.precision,
                   layers_run=cfg.layers if a.layers is None else a.layers, inject=a.inject or [], notes=notes)

    nemo_js = None
    emb_path = a.nemo_emb
    tmp_emb = None
    if a.nemo:
        if not emb_path:
            fd, tmp_emb = tempfile.mkstemp(prefix="vparity_emb_", suffix=".f32")
            os.close(fd)
            emb_path = tmp_emb
        t = time.time()
        nemo_js = run_nemo(a.nemo, a.nemo_weights_dir or a.weights_dir, a.image, emb_path, a.backend)
        summary["nemo_wall_s"] = round(time.time() - t, 3)
        summary["nemo_vision"] = nemo_js.get("vision")
    elif a.nemo_json:
        nemo_js = read_nemo_json(a.nemo_json)

    rc = 0
    if nemo_js is not None:
        keys = ("width_tokens", "height_tokens", "tokens", "resized_width", "resized_height")
        bad = {k: [nemo_js.get(k), info[k]] for k in keys if nemo_js.get(k) != info[k]}
        if nemo_js.get("dim") not in (None, cfg.text_dim):
            bad["dim"] = [nemo_js.get("dim"), cfg.text_dim]
        summary["grid_match"] = not bad
        if bad:
            summary["grid_mismatch"] = bad
            rc = 3

    got = None
    if emb_path:
        nbytes = os.path.getsize(emb_path)
        want = info["tokens"] * cfg.text_dim * 4
        summary["nemo"] = dict(path=emb_path if not tmp_emb else "(temp)", bytes=nbytes, want_bytes=want)
        if nbytes != want:
            summary["nemo"]["shape_ok"] = False
            summary["verdict"] = "shape_mismatch"
            log(f"vision_parity: SHAPE MISMATCH: {emb_path} has {nbytes} bytes, want {info['tokens']}x{cfg.text_dim} f32 = {want}")
            if tmp_emb and not a.keep_emb:
                os.remove(tmp_emb)
            print(json.dumps(summary))
            return 3
        got = np.fromfile(emb_path, dtype="<f4").reshape(-1, cfg.text_dim)
        summary["nemo"].update(shape=list(got.shape), shape_ok=True, finite=bool(np.all(np.isfinite(got))))
        if tmp_emb and not a.keep_emb:
            os.remove(tmp_emb)
    if rc == 3:
        summary["verdict"] = "grid_mismatch"
        print(json.dumps(summary))
        return 3

    precs = [Prec(a.precision)]
    if not a.no_bf16_floor and a.precision != "bf16":
        precs.append(Prec("bf16"))
    if a.dump_stages:
        os.makedirs(a.dump_stages, exist_ok=True)
    W = Weights(a.weights_dir)
    track = Tracker()
    t = time.time()
    try:
        outs = run_reference(W, cfg, patches, info["patch_rows"], info["patch_cols"], precs, n_layers=a.layers,
                             chunk=a.attn_chunk, inject=tuple(a.inject or ()), dump=a.dump_stages,
                             dump_all=a.dump_all_layers, track=track)
    finally:
        W.close()
    ref = outs[a.precision]
    summary["reference"] = dict(shape=list(ref.shape), finite=bool(np.all(np.isfinite(ref))),
                                rms=float(np.sqrt(np.mean(ref * ref))), max_abs=float(np.max(np.abs(ref))),
                                wall_s=round(time.time() - t, 3), weight_bytes_read=W.bytes_read)
    summary["activations"] = track.report()
    if not track.report()["fp16_range_ok"]:
        notes.append("a projection input reaches |x| >= 65504: the engine's tensor-unit (fp16 hi+lo) route would overflow")
    if a.dump_stages:
        np.save(os.path.join(a.dump_stages, "ref_embeddings.npy"), ref.astype(np.float32))
        summary["dump_stages"] = a.dump_stages
    if len(precs) > 1:
        fl = compare(ref, outs["bf16"], info["width_tokens"])
        summary["bf16_floor"] = dict(rel_l2=fl["rel_l2"], cosine=fl["cosine"], token_worst=fl["token_rel_l2"]["worst"])
        log(f"  bf16-emulation vs {a.precision}: {fmt_cmp(fl)}")
    if not summary["reference"]["finite"]:
        rc = 1
        summary["verdict"] = "reference_nonfinite"
    if got is not None:
        if a.layers is not None and a.layers != cfg.layers and not a.nemo_weights_dir:
            notes.append(f"--layers {a.layers} < {cfg.layers}: compare against nemo run on a --make-truncated-dir weights dir")
        c = compare(ref, got, info["width_tokens"])
        summary["compare"] = c
        if "bf16_floor" in summary:
            # < 1: the engine is closer to exact math than a bf16 torch run is
            c["vs_bf16_floor"] = c["rel_l2"] / max(summary["bf16_floor"]["rel_l2"], 1e-300)
        log(f"  nemo vs reference ({a.precision}): {fmt_cmp(c)}")
        finite = summary["nemo"]["finite"]
        tol = a.tol if a.tol is not None else (3e-2 if a.precision == "bf16" else 1e-3)
        summary["tol"] = tol
        if not finite:
            rc, summary["verdict"] = max(rc, 1), "nemo_nonfinite"
        elif not c["rel_l2"] <= tol:
            rc, summary["verdict"] = max(rc, 1), "FAIL"
        else:
            summary["verdict"] = "pass"
        log(f"  verdict: {summary['verdict']} (tol {tol:g})")
    else:
        summary.setdefault("verdict", "reference_only")
    summary["wall_s"] = round(time.time() - t_start, 3)
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(summary, f, indent=1)
    print(json.dumps(summary))
    return rc


DEFAULT_PHOTO = "/System/Library/Desktop Pictures/.thumbnails/Valley Light.heic"  # 356x356 -> 13x13 tokens


def make_test_images(out: str, photo) -> int:
    """The suggested real-run image set. The photo is converted with sips, so it can be HEIC.
    Writes: photo.png (as is), photo.jpg (PIL q92: JPEG decoder path), alpha.png (RGBA ramp plus a
    transparent band: composite path), wide_2400x300.png (> max_image_size: downscale path, 385
    tokens), small_61x37.png (non-multiple: upscale path) and solid_28x28.png (1 token)."""
    Image = need_pil()
    os.makedirs(out, exist_ok=True)
    made = {}
    src = photo or (DEFAULT_PHOTO if os.path.isfile(DEFAULT_PHOTO) else None)
    if src:
        dst = os.path.join(out, "photo.png")
        r = subprocess.run(["sips", "-s", "format", "png", src, "--out", dst], capture_output=True, text=True)
        if r.returncode != 0:
            raise SetupError(f"sips failed on {src}: {r.stderr.strip()}")
        base = mc_convert_to_rgb(Image.open(dst))
    else:  # no photo available: a smooth synthetic scene
        yy, xx = np.mgrid[0:356, 0:356]
        arr = np.stack([xx * 255 / 355, yy * 255 / 355, 128 + 100 * np.sin(xx / 17.0) * np.cos(yy / 23.0)], -1)
        base = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
        dst = os.path.join(out, "photo.png")
        base.save(dst)
    made["photo.png"] = dst
    base.save(os.path.join(out, "photo.jpg"), quality=92)
    made["photo.jpg"] = os.path.join(out, "photo.jpg")
    rgba = np.array(base.convert("RGBA"))
    h, w = rgba.shape[:2]
    rgba[:, :, 3] = np.linspace(0, 255, w).astype(np.uint8)[None, :]
    rgba[h // 3: h // 3 + max(1, h // 8), :, 3] = 0
    Image.fromarray(rgba, "RGBA").save(os.path.join(out, "alpha.png"))
    made["alpha.png"] = os.path.join(out, "alpha.png")
    base.resize((2400, 300), Image.Resampling.BICUBIC).save(os.path.join(out, "wide_2400x300.png"))
    made["wide_2400x300.png"] = os.path.join(out, "wide_2400x300.png")
    base.resize((61, 37), Image.Resampling.BICUBIC).save(os.path.join(out, "small_61x37.png"))
    made["small_61x37.png"] = os.path.join(out, "small_61x37.png")
    Image.new("RGB", (28, 28), (200, 30, 90)).save(os.path.join(out, "solid_28x28.png"))
    made["solid_28x28.png"] = os.path.join(out, "solid_28x28.png")
    info = {}
    for k, p in made.items():
        im = Image.open(p)
        wt, ht = mc_num_tokens(*im.size, 14, 1540, 2)
        info[k] = dict(path=p, size=list(im.size), mode=im.mode, tokens=wt * ht, grid=[wt, ht])
    print(json.dumps(dict(test_images=info, photo_source=src)))
    return 0


def estimate(a) -> int:
    """FLOPs, weight bytes and peak memory of one reference run, plus a runtime estimate from a GEMM
    probe on small random matrices (synthetic; no weights are read)."""
    if a.weights_dir:
        c = VisionCfg(load_params(a.weights_dir))
        d = dict(hidden=c.hidden, layers=c.layers, heads=c.heads, intermediate=c.intermediate, patch=c.patch,
                 merge=c.merge, text_dim=c.text_dim)
    else:
        d = dict(REAL_DIMS)
    wt, ht = (int(v) for v in a.grid.lower().split("x"))
    H, I, L, Tm, p, s = d["hidden"], d["intermediate"], d["layers"], d["text_dim"], d["patch"], d["merge"]
    T = wt * ht
    N = T * s * s
    PD = 3 * p * p
    fl_proj = 2 * N * (4 * H * H + 3 * H * I)
    fl_attn = 2 * 2 * N * N * H
    fl = 2 * N * PD * H + L * (fl_proj + fl_attn) + 2 * T * (s * s * H * H + H * Tm + Tm * Tm)
    wbytes = 2 * (H * PD + L * (4 * H * H + 3 * H * I + 2 * H) + 2 * H + s * s * H * H + H * Tm + Tm * Tm)
    layer_f32 = 4 * (4 * H * H + 3 * H * I + 2 * H)
    chunk = min(N, a.attn_chunk)
    act64 = 8 * N * (6 * H + 3 * I) + 8 * chunk * N * 2
    rng = np.random.default_rng(0)
    M, K, Nn = min(N, 1024), H, min(H, 2048)
    probe = {}
    for name, dt in (("f64", np.float64), ("f32", np.float32)):
        x = rng.standard_normal((M, K)).astype(dt)
        w = rng.standard_normal((Nn, K)).astype(dt)
        best = 1e9
        for _ in range(3):
            t = time.perf_counter()
            _ = x @ w.T
            best = min(best, time.perf_counter() - t)
        probe[name] = 2 * M * K * Nn / best / 1e9
    est = {k: fl / (v * 1e9) for k, v in probe.items()}
    r = dict(dims=d, grid=[wt, ht], tokens=T, patches=N, tflop=round(fl / 1e12, 3),
             tflop_attention_share=round(L * fl_attn / fl, 3), weight_bytes=wbytes,
             gemm_probe_gflops={k: round(v, 1) for k, v in probe.items()},
             est_seconds=dict(f64=round(est["f64"], 1), f32=round(est["f32"], 1),
                              f64_plus_bf16_floor=round(est["f64"] + 1.15 * est["f32"], 1)),
             peak_mem_bytes_approx=dict(one_layer_f32_weights=layer_f32, f64_weight_cast=8 * H * I,
                                        f64_activations=act64,
                                        total=layer_f32 + 8 * H * I + act64 + 4 * T * Tm * 3))
    print(json.dumps(r))
    return 0


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights-dir", help="native weights dir (params.json, manifest.json, dense.bin)")
    ap.add_argument("--image", help="input image (anything PIL opens)")
    ap.add_argument("--nemo-emb", help="raw f32 [tokens, dim] file written by `nemo vision --out`")
    ap.add_argument("--nemo-json", help="file holding nemo vision's stdout (last line = summary JSON): grid cross-check")
    ap.add_argument("--nemo", help="nemo binary: run `nemo vision` first (into --nemo-emb or a temp file)")
    ap.add_argument("--nemo-weights-dir", help="weights dir for --nemo (default --weights-dir; e.g. a truncated dir)")
    ap.add_argument("--backend", default="metal", help="backend for --nemo (default metal)")
    ap.add_argument("--keep-emb", action="store_true", help="keep the temp embedding file of --nemo")
    ap.add_argument("--precision", default="f64", help="reference precision: f64 (default) | f32 | bf16 (emulated)")
    ap.add_argument("--no-bf16-floor", action="store_true",
                    help="skip the bf16-emulation pass (by default it runs alongside and its distance is reported)")
    ap.add_argument("--layers", type=int, help="run only the first N transformer layers (bisection)")
    ap.add_argument("--max-tokens", type=int, default=1024, help="refuse images above this many merged tokens (0 = no limit)")
    ap.add_argument("--max-image-size", type=int, help="override the grid's max_image_size")
    ap.add_argument("--tekken", help="tekken.json for the grid config (default WEIGHTS/tekken.json if present)")
    ap.add_argument("--no-tekken", action="store_true", help="use params.json's vision_encoder grid config only")
    ap.add_argument("--resize", default="auto", choices=("auto", "cv2", "numpy"), help="resize path (auto: cv2 if importable)")
    ap.add_argument("--sips", action="store_true", help="decode via `sips -s format png` (Apple ImageIO, the engine's decoder)")
    ap.add_argument("--attn-chunk", type=int, default=1024, help="query rows per attention block")
    ap.add_argument("--dump-stages", help="write per-stage .npy arrays (float32) into this dir")
    ap.add_argument("--dump-all-layers", action="store_true", help="with --dump-stages: every layer, not just first/last")
    ap.add_argument("--make-truncated-dir", help="write a symlinked weights dir running --layers N vision layers, then exit")
    ap.add_argument("--tol", type=float,
                    help="fail above this embedding rel-L2 (default 1e-3 for f64/f32, 3e-2 for --precision bf16)")
    ap.add_argument("--inject", action="append", choices=INJECTIONS,
                    help="negative control: deliberately break one reference step (repeatable)")
    ap.add_argument("--estimate", action="store_true",
                    help="print the reference's FLOPs / bytes / estimated runtime for --grid (real dims if no "
                         "--weights-dir), from a small synthetic GEMM probe, then exit")
    ap.add_argument("--grid", default="13x13", help="--estimate: merged token grid WxH (default 13x13 = 169 tokens)")
    ap.add_argument("--make-test-images", metavar="DIR",
                    help="write the suggested real-run image set into DIR (photo/jpg/alpha/wide/small/solid), then exit")
    ap.add_argument("--photo", help=f"--make-test-images: source photo, any sips-readable format (default {DEFAULT_PHOTO!r})")
    ap.add_argument("--json-out", help="also write the summary JSON (indented) here")
    ap.add_argument("--quiet", action="store_true", help="no progress on stderr")
    ap.add_argument("--self-test", action="store_true", help="run the self-test on the synthetic vision mini-model")
    ap.add_argument("--synth-dir", help="self-test: synthetic weights dir (default build/vparity/synth; built if missing)")
    ap.add_argument("--work-dir", help="self-test: scratch dir (default build/vparity/selftest)")
    ap.add_argument("--real-dims", action="store_true",
                    help="self-test: also a 2-layer RANDOM tower at the checkpoint's real widths (~285 MB synthetic "
                         "dense.bin under build/vparity/synth_realdims) vs nemo cpu + metal")
    return ap


def main(argv=None) -> int:
    global QUIET
    a = build_parser().parse_args(argv)
    QUIET = a.quiet
    if np is None:
        sys.stderr.write("vision_parity: numpy is required (see --help for the venv command)\n")
        return 2
    try:
        if a.self_test:
            return self_test(a)
        if a.estimate:
            return estimate(a)
        if a.make_test_images:
            return make_test_images(a.make_test_images, a.photo)
        if not a.weights_dir:
            raise SetupError("--weights-dir is required")
        if a.make_truncated_dir:
            if a.layers is None:
                raise SetupError("--make-truncated-dir needs --layers N")
            r = make_truncated_dir(a.weights_dir, a.make_truncated_dir, a.layers)
            print(json.dumps(r))
            return 0
        if not a.image:
            raise SetupError("--image is required")
        if a.nemo and a.nemo_json:
            raise SetupError("--nemo and --nemo-json are exclusive")
        Prec(a.precision)
        return main_run(a)
    except SetupError as e:
        sys.stderr.write(f"vision_parity: error: {e}\n")
        print(json.dumps(dict(tool="vision_parity", verdict="error", error=str(e))))
        return 2


# =====================================================================================
# self-test (synthetic weights only)
# =====================================================================================


class Checks:
    def __init__(self):
        self.n = 0
        self.failed: list[str] = []
        self.results: dict = {}

    def ok(self, cond: bool, what: str, detail: str = ""):
        self.n += 1
        if not cond:
            self.failed.append(what + (f" ({detail})" if detail else ""))
        log(f"  [{'ok' if cond else 'FAIL'}] {what}{(': ' + detail) if detail else ''}")
        return cond


def rel(a, b) -> float:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def write_test_images(work: str) -> dict:
    """Synthetic images covering the decode / composite / resize paths. Returns {name: path}."""
    Image = need_pil()
    rng = np.random.default_rng(20261218)
    out = {}

    def save(name, im, **kw):
        p = os.path.join(work, name)
        im.save(p, **kw)
        out[name] = p

    save("rgb_61x37.png", Image.fromarray((rng.random((37, 61, 3)) * 255).astype(np.uint8), "RGB"))
    rgba = (rng.random((37, 61, 4)) * 255).astype(np.uint8)
    rgba[:10, :, 3] = 0
    rgba[10:20, :, 3] = 255
    save("rgba_61x37.png", Image.fromarray(rgba, "RGBA"))
    save("solid_28x28.png", Image.new("RGB", (28, 28), (200, 30, 90)))
    yy, xx = np.mgrid[0:150, 0:200]
    smooth = np.stack([xx * 255 / 199, yy * 255 / 149, (xx + yy) * 255 / 348], -1)
    smooth = np.clip(smooth + rng.normal(0, 6, smooth.shape), 0, 255).astype(np.uint8)
    save("photo_200x150.png", Image.fromarray(smooth, "RGB"))
    save("photo_200x150.jpg", Image.fromarray(smooth, "RGB"), quality=90)
    save("wide_1600x20.png", Image.fromarray((rng.random((20, 1600, 3)) * 255).astype(np.uint8), "RGB"))
    save("gray_45x30.png", Image.fromarray((rng.random((30, 45)) * 255).astype(np.uint8), "L"))
    save("pal_40x40.png", Image.fromarray(smooth[:40, :40], "RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=32))
    return out


def write_synth_realdims(out: str, layers: int = 2, seed: int = 5) -> None:
    """A SYNTHETIC tower at the checkpoint's real widths (REAL_DIMS) with `layers` blocks of random
    BF16 weights, about 285 MB for 2 layers. It exercises the engine's real-size kernel paths:
    head_dim 128 flash attention, the 2048 / 6144 / 8192-wide BF16 projections and the 3072 adapter.
    These are random weights, not the checkpoint."""
    d = REAL_DIMS
    H, I, T, P, s = d["hidden"], d["intermediate"], d["text_dim"], d["patch"], d["merge"]
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    tensors, off = {}, 0
    with open(os.path.join(out, "dense.bin"), "wb") as f:
        def put(name, shape, std=None, mean=0.0):
            nonlocal off
            pad = (-off) % 64
            f.write(b"\0" * pad)
            off += pad
            a = rng.standard_normal(shape, dtype=np.float32) * np.float32(std) + np.float32(mean)
            u = a.view(np.uint32)
            b = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2")
            f.write(b.tobytes())
            tensors[name] = dict(f="dense", off=off, n=b.nbytes, dt="BF16", shape=list(shape), role="dense",
                                 layer=-1, expert=None)
            off += b.nbytes

        put("vision_encoder.patch_conv.weight", (H, 3, P, P), 1 / math.sqrt(3 * P * P))
        put("vision_encoder.ln_pre.weight", (H,), 0.1, 1.0)
        for li in range(layers):
            b = f"vision_encoder.transformer.layers.{li}."
            put(b + "attention_norm.weight", (H,), 0.1, 1.0)
            for wn, g in (("wq", 1.5), ("wk", 1.5), ("wv", 1.0), ("wo", 1.0)):
                put(b + f"attention.{wn}.weight", (H, H), g / math.sqrt(H))
            put(b + "ffn_norm.weight", (H,), 0.1, 1.0)
            put(b + "feed_forward.w1.weight", (I, H), 1 / math.sqrt(H))
            put(b + "feed_forward.w3.weight", (I, H), 1 / math.sqrt(H))
            put(b + "feed_forward.w2.weight", (H, I), 1 / math.sqrt(I))
        put("pre_mm_projector_norm.weight", (H,), 0.1, 1.0)
        put("patch_merger.merging_layer.weight", (H, H * s * s), 1 / math.sqrt(H * s * s))
        put("vision_language_adapter.w_in.weight", (T, H), 1 / math.sqrt(H))
        put("vision_language_adapter.w_out.weight", (T, T), 1 / math.sqrt(T))
    with open(os.path.join(out, "experts.bin"), "wb") as f:
        f.write(b"\0" * 64)
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(dict(format="nemo-weights-v1", model="SYNTHETIC-realdims-random", align=64,
                       files=dict(dense="dense.bin", experts="experts.bin"), tensors=tensors, expert_ranges={}), f)
    params = dict(dim=T, norm_eps=1e-5, vision_encoder=dict(
        hidden_size=H, num_channels=3, max_image_size=1540, patch_size=P, rope_theta=10000.0, intermediate_size=I,
        num_hidden_layers=layers, num_attention_heads=d["heads"], image_size=1540, spatial_merge_size=s,
        add_pre_mm_projector_layer_norm=True, mm_projector_id="patch_merge", adapter_bias=False,
        projector_gelu_tanh_approximate=True, image_token_id=10, image_break_token_id=12, image_end_token_id=13))
    with open(os.path.join(out, "params.json"), "w") as f:
        json.dump(params, f)


def ensure_synth(synth: str) -> None:
    if os.path.isfile(os.path.join(synth, "manifest.json")):
        return
    log(f"  building the synthetic vision model -> {synth}")
    subprocess.run(["make", "-s", "-f", os.path.join(REPO_ROOT, "tests/diag.mk"), "diag-synth"], check=True)
    os.makedirs(synth, exist_ok=True)
    subprocess.run([os.path.join(REPO_ROOT, "build/diag_synth"), "vision", synth], check=True, capture_output=True)


def self_test(a) -> int:
    t0 = time.time()
    synth = a.synth_dir or os.path.join(REPO_ROOT, "build/vparity/synth")
    work = a.work_dir or os.path.join(REPO_ROOT, "build/vparity/selftest")
    os.makedirs(work, exist_ok=True)
    ensure_synth(synth)
    W = Weights(synth)
    if not W.model.startswith("SYNTHETIC"):
        raise SetupError(f"--self-test refuses non-synthetic weights (manifest model {W.model!r})")
    cfg = VisionCfg(load_params(synth))
    C = Checks()
    R = C.results
    cv2 = have_cv2()
    need_pil()
    import PIL
    R["env"] = dict(python=sys.version.split()[0], numpy=np.__version__, pillow=PIL.__version__,
                    cv2=getattr(cv2, "__version__", None), mistral_common=None)
    try:  # optional: cross-check preprocessing against the real library
        import mistral_common
        import mistral_common.tokens.tokenizers.image as mci
        R["env"]["mistral_common"] = mistral_common.__version__
    except Exception:
        mci = None
    log(f"self-test: synthetic model {synth} ({cfg.summary()})")
    imgs = write_test_images(work)

    # ---- A. preprocessing ----------------------------------------------------------
    log("A. preprocessing")
    sizes = [(61, 37), (1600, 20), (28, 28), (29, 28), (1540, 1540), (1541, 1541), (3000, 100), (1, 1), (56, 57),
             (2000, 1000), (1000, 2000), (4621, 1540), (1555, 7)]
    table = {f"{w}x{h}": mc_num_tokens(w, h, 14, 1540, 2) for w, h in sizes}
    C.ok(table["61x37"] == (3, 2) and table["1600x20"] == (55, 1) and table["28x28"] == (1, 1)
         and table["29x28"] == (2, 1) and table["1540x1540"] == (55, 55), "grid formula hand table", str(table))
    if mci is not None:
        enc = mci.ImageEncoder(mci.ImageConfig(14, 1540, 2), mci.SpecialImageIDs(10, 12, 13))
        Image = need_pil()
        diffs = [s for s in sizes if enc._image_to_num_tokens(Image.new("RGB", s)) != mc_num_tokens(*s, 14, 1540, 2)]
        C.ok(not diffs, "grid == mistral_common _image_to_num_tokens", f"{len(sizes)} sizes, diffs {diffs}")
    row = np.array([[[v, v, v] for v in (0.0, 100.0, 200.0, 255.0)]], np.float32)
    g_np = resize_bicubic_np(row, 2, 1)[0, :, 0]
    C.ok(list(g_np) == [40.625, 236.875], "numpy bicubic golden 4->2 = {40.625, 236.875}", str(list(g_np)))
    if cv2 is not None:
        g_cv = cv2.resize(row, (2, 1), interpolation=cv2.INTER_CUBIC)[0, :, 0]
        C.ok(list(g_cv) == [40.625, 236.875], "cv2 golden 4->2 = {40.625, 236.875}", str(list(g_cv)))
        rng = np.random.default_rng(7)
        worst = 0.0
        for (w, h, dw, dh) in [(61, 37, 84, 56), (1600, 20, 1540, 28), (200, 150, 196, 140), (45, 30, 56, 56),
                               (13, 9, 28, 28), (300, 7, 28, 28)]:
            im = (rng.random((h, w, 3)) * 255).astype(np.float32)
            worst = max(worst, float(np.max(np.abs(cv2.resize(im, (dw, dh), interpolation=cv2.INTER_CUBIC)
                                                   - resize_bicubic_np(im, dw, dh)))))
        R["numpy_vs_cv2_resize_max_abs"] = worst
        C.ok(worst < 2e-3, "numpy bicubic fallback vs cv2 (6 up/down cases)", f"max abs {worst:.3e} of 255")
    if mci is not None and cv2 is not None:
        Image = need_pil()
        worst = 0.0
        for name in ("rgb_61x37.png", "rgba_61x37.png", "gray_45x30.png", "pal_40x40.png", "photo_200x150.jpg",
                     "wide_1600x20.png"):
            im = Image.open(imgs[name])
            wt, ht = enc._image_to_num_tokens(im)
            mc_chw = mci.transform_image(im, (wt * 28, ht * 28))
            ours, info = preprocess(imgs[name], 14, 1540, 2)
            mc_p, _, _ = pack_patches(mc_chw, 14)
            worst = max(worst, float(np.max(np.abs(mc_p - ours))))
        C.ok(worst == 0.0, "preprocess == mistral_common transform_image + pack (6 images incl. RGBA/L/P/JPEG)",
             f"max abs {worst:.3e}")
    p_np, _ = preprocess(imgs["rgb_61x37.png"], 14, 1540, 2, resize="numpy")
    p_auto, info_auto = preprocess(imgs["rgb_61x37.png"], 14, 1540, 2)
    R["resize_path"] = info_auto["resize_path"]
    C.ok(p_np.shape == p_auto.shape and float(np.max(np.abs(p_np - p_auto))) < 1e-4,
         "patches: numpy resize path ~= auto path", f"max abs {float(np.max(np.abs(p_np - p_auto))):.2e}")
    # patchify + linear == a direct stride-p convolution over the CHW image
    rngc = np.random.default_rng(3)
    chw = rngc.normal(size=(3, 56, 84))
    Wc = rngc.normal(size=(5, 3, 14, 14))
    pp, r_, c_ = pack_patches(chw, 14)
    conv = np.array([[np.sum(chw[:, i * 14:(i + 1) * 14, j * 14:(j + 1) * 14] * Wc[o]) for o in range(5)]
                     for i in range(r_) for j in range(c_)])
    C.ok(rel(pp @ Wc.reshape(5, -1).T, conv) < 1e-13, "patchify + linear == stride-14 conv2d", f"{r_}x{c_} grid")

    # ---- B. tower invariants -------------------------------------------------------
    log("B. reference invariants (f64)")
    patches, info = preprocess(imgs["photo_200x150.png"], cfg.patch, cfg.max_image_size, cfg.merge)
    rows, cols = info["patch_rows"], info["patch_cols"]
    f64, f32, bf = Prec("f64"), Prec("f32"), Prec("bf16")
    out = run_reference(W, cfg, patches, rows, cols, [f64, f32, bf])
    ref = out["f64"]
    C.ok(ref.shape == (info["tokens"], cfg.text_dim) and bool(np.all(np.isfinite(ref))),
         "end-to-end shape + finite", f"{ref.shape}, rms {np.sqrt(np.mean(ref * ref)):.3e}")
    R["f32_vs_f64"] = rel(out["f32"], ref)
    R["bf16emu_vs_f64"] = rel(out["bf16"], ref)
    C.ok(R["f32_vs_f64"] < 1e-5, "f32 reference vs f64", f"rel-L2 {R['f32_vs_f64']:.2e}")
    C.ok(1e-4 < R["bf16emu_vs_f64"] < 1e-1, "bf16 emulation vs f64 is bf16-scale", f"rel-L2 {R['bf16emu_vs_f64']:.2e}")
    perm = np.random.default_rng(11).permutation(rows * cols)
    outp = run_reference(W, cfg, patches, rows, cols, [f64], order=perm)["f64"]
    C.ok(rel(outp, ref) < 1e-12, "permutation equivariance (token order shuffled, positions kept)",
         f"rel {rel(outp, ref):.1e}")
    outc = run_reference(W, cfg, patches, rows, cols, [f64], chunk=7)["f64"]
    C.ok(rel(outc, ref) < 1e-13, "attention query chunking (7) == unchunked", f"rel {rel(outc, ref):.1e}")
    y = np.random.default_rng(5).normal(size=(6 * 8, 10))
    C.ok(np.array_equal(unfold_merge(y, 6, 8, 2), merge_by_index(y, 6, 8, 2)),
         "F.unfold merge == _make_merge_indices merge (exact)")
    C.ok(np.array_equal(unfold_merge(y, 6, 8, 2)[0, :8], np.array([y[0, 0], y[1, 0], y[8, 0], y[9, 0],
                                                                   y[0, 1], y[1, 1], y[8, 1], y[9, 1]])),
         "merge layout v[4d + j] (channel-major, j row-major in the 2x2 block)")
    # RoPE: complex-multiply form == real cos/sin form; relative-position property
    hd = cfg.head_dim
    rr = np.random.default_rng(9)
    qv = rr.normal(size=(1, hd))
    kv = rr.normal(size=(1, hd))

    def rot(x, r, c):
        tab = rope_tables(f64, cfg, np.array([r]), np.array([c]))
        return apply_rope(f64, x, tab, 1, hd)

    def rot_complex(x, r, c):
        tab = rope_tables(f64, cfg, np.array([r]), np.array([c]))
        z = x.reshape(-1, 2) @ np.array([1, 1j])
        zr = z * (tab[0][0] + 1j * tab[1][0])
        return np.stack([zr.real, zr.imag], -1).reshape(1, hd)

    C.ok(rel(rot(qv, 3, 5), rot_complex(qv, 3, 5)) < 1e-14, "RoPE real form == complex view_as_complex form")
    d1 = float(np.sum(rot(qv, 2, 7) * rot(kv, 5, 1)))
    d2 = float(np.sum(rot(qv, 12, 9) * rot(kv, 15, 3)))
    C.ok(abs(d1 - d2) < 1e-11 * max(1.0, abs(d1)), "2D RoPE scores depend only on (dr, dc)", f"{d1:.6f} vs {d2:.6f}")
    C.ok(abs(np.linalg.norm(rot(qv, 40, 33)) - np.linalg.norm(qv)) < 1e-12, "RoPE preserves norms")
    ap = np.random.default_rng(13).normal(size=(17, 3 * 8))
    att = attention(f64, ap, ap * 0.5, ap, 3, 8, chunk=4)
    sc = np.einsum("ihd,jhd->hij", ap.reshape(17, 3, 8), (ap * 0.5).reshape(17, 3, 8)) / math.sqrt(8)
    pr = np.exp(sc - sc.max(-1, keepdims=True))
    pr /= pr.sum(-1, keepdims=True)
    naive = np.einsum("hij,jhd->ihd", pr, ap.reshape(17, 3, 8)).reshape(17, 24)
    C.ok(rel(att, naive) < 1e-14, "attention == naive einsum softmax (n=17, heads=3, hd=8)")

    # ---- C. engine parity (synthetic) ----------------------------------------------
    nemo = a.nemo or os.path.join(REPO_ROOT, "build/nemo")
    R["engine"] = {}
    if not os.access(nemo, os.X_OK):
        log(f"C. engine parity SKIPPED (no nemo binary at {nemo}; make -f tests/diag.mk nemo)")
        R["engine"]["skipped"] = nemo
    else:
        log(f"C. engine parity vs {nemo}")
        backends = ["cpu", "metal"]
        tol_png = 1e-4
        for name, path in imgs.items():
            pt, inf = preprocess(path, cfg.patch, cfg.max_image_size, cfg.merge)
            refs = run_reference(W, cfg, pt, inf["patch_rows"], inf["patch_cols"], [f64, bf])
            for be in backends:
                emb = os.path.join(work, f"emb_{name}_{be}.f32")
                try:
                    js = run_nemo(nemo, synth, path, emb, be)
                except SetupError as e:
                    if be == "metal":
                        log(f"  metal unavailable: {e}")
                        backends = ["cpu"]
                        break
                    raise
                grid_ok = all(js[k] == inf[k] for k in ("width_tokens", "height_tokens", "tokens", "resized_width",
                                                        "resized_height"))
                got = np.fromfile(emb, dtype="<f4")
                shape_ok = got.size == inf["tokens"] * cfg.text_dim
                got = got.reshape(-1, cfg.text_dim) if shape_ok else got
                c = compare(refs["f64"], got, inf["width_tokens"]) if shape_ok else None
                fl = rel(refs["bf16"], refs["f64"])
                key = f"{name}/{be}"
                R["engine"][key] = dict(tokens=inf["tokens"], grid_ok=grid_ok, shape_ok=shape_ok,
                                        rel_l2=c and c["rel_l2"], cosine=c and c["cosine"],
                                        worst_token=c and c["token_rel_l2"]["worst"], bf16_floor=fl)
                tol = 5e-2 if name.endswith(".jpg") else tol_png
                C.ok(grid_ok and shape_ok and c is not None and c["rel_l2"] <= tol,
                     f"nemo[{be}] {name} vs f64 reference (tol {tol:g})",
                     (fmt_cmp(c) + f"  | bf16-floor {fl:.2e}") if c else "grid/shape mismatch")
        # JPEG decoded the engine's way (ImageIO via sips) separates decoder deltas from the tower
        if shutil.which("sips"):
            pt, inf = preprocess(imgs["photo_200x150.jpg"], cfg.patch, cfg.max_image_size, cfg.merge, sips=True)
            r_s = run_reference(W, cfg, pt, inf["patch_rows"], inf["patch_cols"], [f64])["f64"]
            got = np.fromfile(os.path.join(work, "emb_photo_200x150.jpg_cpu.f32"), dtype="<f4").reshape(-1, cfg.text_dim)
            pt_pil, _ = preprocess(imgs["photo_200x150.jpg"], cfg.patch, cfg.max_image_size, cfg.merge)
            R["jpeg_decoder"] = dict(patch_max_abs_pil_vs_imageio=float(np.max(np.abs(pt - pt_pil))),
                                     nemo_vs_ref_sips=rel(got, r_s))
            C.ok(rel(got, r_s) <= tol_png, "nemo[cpu] JPEG vs reference decoded via sips (ImageIO)",
                 f"rel-L2 {rel(got, r_s):.2e}; PIL-vs-ImageIO patch max|d| {R['jpeg_decoder']['patch_max_abs_pil_vs_imageio']:.3f}")
        # layer bisection through a truncated (symlinked) weights dir
        trunc = os.path.join(work, "synth_l1")
        make_truncated_dir(synth, trunc, 1)
        pt, inf = preprocess(imgs["photo_200x150.png"], cfg.patch, cfg.max_image_size, cfg.merge)
        r1 = run_reference(W, cfg, pt, inf["patch_rows"], inf["patch_cols"], [f64], n_layers=1)["f64"]
        emb = os.path.join(work, "emb_trunc1.f32")
        run_nemo(nemo, trunc, imgs["photo_200x150.png"], emb, "cpu")
        g1 = np.fromfile(emb, dtype="<f4").reshape(-1, cfg.text_dim)
        R["truncated_l1"] = dict(rel_l2=rel(g1, r1), vs_full_ref=rel(g1, ref))
        C.ok(rel(g1, r1) <= tol_png and rel(g1, ref) > 1e-2, "truncated dir (1 layer): nemo == reference --layers 1",
             f"rel-L2 {rel(g1, r1):.2e}; vs the 2-layer reference {rel(g1, ref):.2e}")
        # negative controls: each injected reference bug must stand far above the engine-vs-reference
        # noise; also record whether the default --tol (1e-3) alone would flag it
        got = np.fromfile(os.path.join(work, "emb_photo_200x150.png_cpu.f32"), dtype="<f4").reshape(-1, cfg.text_dim)
        noise = rel(got, ref)
        R["negative_controls"] = {"engine_noise": noise}
        for inj in INJECTIONS:
            bad = run_reference(W, cfg, patches, rows, cols, [f64], inject=(inj,))["f64"]
            r_bad = rel(got, bad)
            R["negative_controls"][inj] = dict(rel_l2=r_bad, caught_at_tol_1e3=r_bad > 1e-3)
            C.ok(r_bad > 20 * noise, f"negative control '{inj}' separates from engine noise",
                 f"rel-L2 {r_bad:.2e} vs noise {noise:.1e}; {'caught' if r_bad > 1e-3 else 'NOT caught'} at tol 1e-3")
    # ---- D. CLI: shape-mismatch exit code ------------------------------------------
    log("D. CLI contract")
    bogus = os.path.join(work, "bogus.f32")
    np.zeros(7, np.float32).tofile(bogus)
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "--weights-dir", synth, "--image",
                        imgs["rgb_61x37.png"], "--nemo-emb", bogus, "--quiet"], capture_output=True, text=True)
    C.ok(r.returncode == 3 and json.loads(r.stdout.strip().splitlines()[-1])["verdict"] == "shape_mismatch",
         "wrong-size embedding file -> exit 3, verdict shape_mismatch", f"rc {r.returncode}")
    emb_ok = os.path.join(work, "emb_rgb_61x37.png_cpu.f32")
    if os.path.isfile(emb_ok):
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--weights-dir", synth, "--image",
                            imgs["rgb_61x37.png"], "--nemo-emb", emb_ok, "--quiet"], capture_output=True, text=True)
        js = json.loads(r.stdout.strip().splitlines()[-1])
        C.ok(r.returncode == 0 and js["verdict"] == "pass" and "bf16_floor" in js and js["activations"]["fp16_range_ok"],
             "CLI compare on a good file -> exit 0, verdict pass, bf16_floor + activation ranges reported",
             f"rc {r.returncode} rel-L2 {js.get('compare', {}).get('rel_l2')}")
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--weights-dir", synth, "--image",
                            imgs["rgb_61x37.png"], "--nemo-emb", emb_ok, "--quiet", "--inject", "rope_swap"],
                           capture_output=True, text=True)
        js = json.loads(r.stdout.strip().splitlines()[-1])
        C.ok(r.returncode == 1 and js["verdict"] == "FAIL", "CLI compare with an injected bug -> exit 1, verdict FAIL",
             f"rc {r.returncode} rel-L2 {js.get('compare', {}).get('rel_l2', 0):.2e}")
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--weights-dir", synth, "--image",
                            imgs["rgb_61x37.png"], "--nemo", nemo, "--backend", "cpu", "--quiet"],
                           capture_output=True, text=True)
        js = json.loads(r.stdout.strip().splitlines()[-1])
        C.ok(r.returncode == 0 and js["verdict"] == "pass" and js.get("grid_match") is True,
             "CLI --nemo (runs nemo vision itself) -> exit 0, grid_match", f"rc {r.returncode}")
    W.close()
    # ---- E. real widths, random weights (opt-in: ~285 MB synthetic dense.bin under build/) -----
    if a.real_dims and os.access(nemo, os.X_OK):
        log("E. real-width random tower (2 layers) vs nemo")
        rd = os.path.join(os.path.dirname(synth), "synth_realdims")
        if not os.path.isfile(os.path.join(rd, "manifest.json")):
            log(f"  writing {rd}")
            write_synth_realdims(rd)
        Wr = Weights(rd)
        if not Wr.model.startswith("SYNTHETIC"):
            raise SetupError(f"{rd} is not synthetic")
        cr = VisionCfg(load_params(rd))
        Image = need_pil()
        yy, xx = np.mgrid[0:364, 0:364]
        big = np.stack([xx * 255 / 363, yy * 255 / 363, 255 - (xx + yy) * 255 / 726], -1)
        big = np.clip(big + np.random.default_rng(1).normal(0, 8, big.shape), 0, 255).astype(np.uint8)
        imgs["photo_364x364.png"] = os.path.join(work, "photo_364x364.png")
        Image.fromarray(big, "RGB").save(imgs["photo_364x364.png"])
        R["real_dims"] = {}
        for name in ("photo_200x150.png", "photo_364x364.png"):
            pt, inf = preprocess(imgs[name], cr.patch, cr.max_image_size, cr.merge)
            tr = Tracker()
            t = time.time()
            refs = run_reference(Wr, cr, pt, inf["patch_rows"], inf["patch_cols"], [f64], track=tr)
            t64 = time.time() - t
            t = time.time()
            r_bf = run_reference(Wr, cr, pt, inf["patch_rows"], inf["patch_cols"], [bf])["bf16"]
            tbf = time.time() - t
            fl = rel(r_bf, refs["f64"])
            ent = dict(tokens=inf["tokens"], patches=inf["patch_rows"] * inf["patch_cols"], ref_f64_s=round(t64, 2),
                       ref_bf16_s=round(tbf, 2), bf16_floor=fl, activations=tr.report()["max_abs"])
            for be in ("cpu", "metal"):
                emb = os.path.join(work, f"emb_rd_{name}_{be}.f32")
                t = time.time()
                try:
                    js = run_nemo(nemo, rd, imgs[name], emb, be)
                except SetupError as e:
                    log(f"  {be} unavailable: {e}")
                    continue
                got = np.fromfile(emb, dtype="<f4").reshape(-1, cr.text_dim)
                c = compare(refs["f64"], got, inf["width_tokens"])
                ent[be] = dict(rel_l2=c["rel_l2"], cosine=c["cosine"], worst_token=c["token_rel_l2"]["worst"],
                               max_abs=c["max_abs"], encode_ms=js["vision"]["encode_ms"], wall_s=round(time.time() - t, 2))
                C.ok(c["rel_l2"] <= 1e-4, f"real widths: nemo[{be}] {name} ({inf['tokens']} tok) vs f64 reference",
                     fmt_cmp(c) + f"  | bf16-floor {fl:.2e}")
            R["real_dims"][name] = ent
            log(f"  reference f64 {t64:.2f}s, bf16-emu {tbf:.2f}s for 2 layers, {ent['patches']} patches")
        Wr.close()
    R["checks"] = C.n
    R["failed"] = C.failed
    R["wall_s"] = round(time.time() - t0, 2)
    log(f"self-test: {C.n - len(C.failed)}/{C.n} checks passed in {R['wall_s']}s")
    print(json.dumps(dict(tool="vision_parity", self_test=R, verdict="pass" if not C.failed else "FAIL")))
    return 0 if not C.failed else 1


if __name__ == "__main__":
    sys.exit(main())
