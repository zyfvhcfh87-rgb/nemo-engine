"""MXFP4 numpy reference for nemo-engine.

Format (OCP Microscaling Formats (MX) Specification v1.0, Sept 2023):

  * MX block (spec §5, "Microscaling (MX) Formats" / §5.1 basic format, Table 1
    "MXFP4": element FP4 E2M1, block size k = 32, scale E8M0):
        v_i = X * P_i          for i in [0, 32)
    where X is the block's shared scale and P_i the private element.
    If X is NaN, every v_i is NaN (spec §5.1/§5.2).
  * Element: FP4 E2M1 (spec §5.3.3): 1 sign bit, 2 exponent bits (bias 1),
    1 mantissa bit, no Inf/NaN. Representable magnitudes
        {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    (code 0b0001 = 0.5 is the only subnormal).
  * Scale: E8M0 (spec §5.4.1): unsigned 8-bit biased exponent, bias 127, no
    sign/mantissa: X = 2^(s - 127) for s in [0, 254]; s = 0xFF is NaN.
    The model card calls this "ue8m0".

Storage layout (what the released shapes imply; the spec does not define
packing):
  * Weight W is logically [N, K] (row = output feature, K = input/contiguous
    dim). Packed as uint8 [N, K/2]: two E2M1 nibbles per byte.
  * Scales are uint8 [N, K/32]: one E8M0 byte per 32 consecutive elements of
    a row (block j covers W[n, 32j : 32j+32]).
    Check vs. manifest: w1 [4096, 384] U8 -> 4096 x 768 fp4, scale [4096, 24]
    = 768/32. w2 [768, 2048] U8 -> 768 x 4096 fp4, scale [768, 128] = 4096/32.
    Both consistent.
  * Nibble order within a byte is NOT fixed by the spec. Default here is
    ORDER_INTERLEAVED (element 2i in the LOW nibble, 2i+1 in the HIGH nibble),
    the convention of the HF/OpenAI gpt-oss MXFP4 checkpoints and torchao.
    ORDER_SPLIT_HALF (llama.cpp block_mxfp4 style: within each 32-block byte j
    holds element j in the low nibble and element j+16 in the high nibble) is
    implemented too so the kernel can be switched once the real checkpoint
    layout is confirmed against the CUDA reference / llama.cpp oracle.
"""

from __future__ import annotations

import numpy as np

BLOCK = 32

ORDER_INTERLEAVED = "interleaved"  # byte b: lo = elem 2b, hi = elem 2b+1
ORDER_SPLIT_HALF = "split_half"    # per 32-block, byte j: lo = elem j, hi = elem j+16

# E2M1 code -> value. Code bits: [3]=sign, [2:1]=exponent (bias 1), [0]=mantissa.
#   e=0: subnormal, value = m * 0.5
#   e>0: value = (1 + m/2) * 2^(e-1)
E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def e2m1_decode_bits(code: np.ndarray) -> np.ndarray:
    """Decode E2M1 codes from the bit fields (cross-check for E2M1_LUT)."""
    code = np.asarray(code, dtype=np.uint8)
    sign = np.where(code & 0x8, -1.0, 1.0)
    e = (code >> 1) & 0x3
    m = (code & 0x1).astype(np.float64)
    mag = np.where(e == 0, m * 0.5, (1.0 + m * 0.5) * np.exp2(e.astype(np.float64) - 1.0))
    return (sign * mag).astype(np.float32)


def e8m0_to_f32(s: np.ndarray) -> np.ndarray:
    """E8M0 scale byte -> float32: 2^(s-127); 0xFF -> NaN. s=0 -> 2^-127 (fp32 subnormal)."""
    s = np.asarray(s, dtype=np.uint8)
    exp = np.where(s == 0xFF, 0, s.astype(np.int32) - 127)  # avoid 2^128 overflow warning
    out = np.ldexp(np.float32(1.0), exp).astype(np.float32)
    return np.where(s == 0xFF, np.float32(np.nan), out).astype(np.float32)


# ---------------------------------------------------------------- packing

def pack_nibbles(codes: np.ndarray, order: str = ORDER_INTERLEAVED) -> np.ndarray:
    """codes uint8 [N, K] (values 0..15) -> packed uint8 [N, K/2]."""
    codes = np.asarray(codes, dtype=np.uint8)
    n, k = codes.shape
    assert k % BLOCK == 0, k
    assert codes.max(initial=0) < 16
    if order == ORDER_INTERLEAVED:
        lo, hi = codes[:, 0::2], codes[:, 1::2]
    elif order == ORDER_SPLIT_HALF:
        b = codes.reshape(n, k // BLOCK, BLOCK)
        lo, hi = b[:, :, :16].reshape(n, k // 2), b[:, :, 16:].reshape(n, k // 2)
    else:
        raise ValueError(order)
    return (lo | (hi << 4)).astype(np.uint8)


def unpack_nibbles(packed: np.ndarray, order: str = ORDER_INTERLEAVED) -> np.ndarray:
    """packed uint8 [N, K/2] -> codes uint8 [N, K]."""
    packed = np.asarray(packed, dtype=np.uint8)
    n, kh = packed.shape
    k = kh * 2
    lo, hi = packed & 0x0F, packed >> 4
    if order == ORDER_INTERLEAVED:
        out = np.empty((n, k), np.uint8)
        out[:, 0::2], out[:, 1::2] = lo, hi
        return out
    if order == ORDER_SPLIT_HALF:
        lo = lo.reshape(n, k // BLOCK, 16)
        hi = hi.reshape(n, k // BLOCK, 16)
        return np.concatenate([lo, hi], axis=2).reshape(n, k)
    raise ValueError(order)


def random_mxfp4(n: int, k: int, rng: np.random.Generator,
                 scale_lo: int = 117, scale_hi: int = 131,
                 order: str = ORDER_INTERLEAVED):
    """Random synthetic MXFP4 tensor: (packed [n,k/2] u8, scales [n,k/32] u8, codes [n,k])."""
    assert k % BLOCK == 0
    codes = rng.integers(0, 16, size=(n, k), dtype=np.uint8)
    scales = rng.integers(scale_lo, scale_hi + 1, size=(n, k // BLOCK), dtype=np.uint8)
    return pack_nibbles(codes, order), scales, codes


# ---------------------------------------------------------------- dequant / matvec

def dequant(packed: np.ndarray, scales: np.ndarray, order: str = ORDER_INTERLEAVED) -> np.ndarray:
    """packed [N, K/2] u8 + scales [N, K/32] u8 -> W fp32 [N, K].

    W[n, k] = e2m1(code[n, k]) * 2^(scales[n, k // 32] - 127). Exact in fp32
    for scales in [1, 254] (product of a <=3-significant-bit value and a power of 2).
    """
    codes = unpack_nibbles(packed, order)
    n, k = codes.shape
    assert scales.shape == (n, k // BLOCK), (scales.shape, (n, k // BLOCK))
    vals = E2M1_LUT[codes]
    return (vals * np.repeat(e8m0_to_f32(scales), BLOCK, axis=1)).astype(np.float32)


def matvec_ref(x: np.ndarray, packed: np.ndarray, scales: np.ndarray,
               order: str = ORDER_INTERLEAVED, acc: str = "f64") -> np.ndarray:
    """y = x @ W^T with W dequantized from MXFP4. x [K] (fp32 values, possibly
    bf16-rounded). acc='f64' for a high-precision oracle, 'f32' for fp32 accumulate."""
    w = dequant(packed, scales, order)
    if acc == "f64":
        return (w.astype(np.float64) @ np.asarray(x, np.float64)).astype(np.float32)
    return (w @ np.asarray(x, np.float32)).astype(np.float32)


# ---------------------------------------------------------------- bf16 helpers

def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """fp32 -> bf16 bit pattern (uint16), round-to-nearest-even (no NaN inputs)."""
    u = np.asarray(x, np.float32).view(np.uint32)
    rounding = ((u >> 16) & 1) + np.uint32(0x7FFF)
    return ((u + rounding) >> 16).astype(np.uint16)


def bf16_bits_to_f32(b: np.ndarray) -> np.ndarray:
    return (np.asarray(b, np.uint16).astype(np.uint32) << 16).view(np.float32)


def round_to_bf16(x: np.ndarray) -> np.ndarray:
    return bf16_bits_to_f32(f32_to_bf16_bits(x))


# ---------------------------------------------------------------- quantizer (bonus)

def quantize_mxfp4(w: np.ndarray, order: str = ORDER_INTERLEAVED):
    """fp32 W [N, K] -> (packed, scales) following OCP MX v1.0 §6.3 conversion:
    shared exp X = floor(log2(amax_block)) - emax_elem (emax for E2M1 = 2),
    elements = RNE(W / 2^X) to E2M1, saturating at +-6. Not used by the kernel;
    handy for realistic synthetic data and future converter work."""
    w = np.asarray(w, np.float32)
    n, k = w.shape
    b = w.reshape(n, k // BLOCK, BLOCK).astype(np.float64)
    amax = np.abs(b).max(axis=2)
    e = np.where(amax > 0, np.floor(np.log2(np.where(amax > 0, amax, 1.0))) - 2, -127)
    e = np.clip(e, -127, 127).astype(np.int32)
    scaled = b / np.exp2(e)[..., None]
    mags = E2M1_LUT[:8].astype(np.float64)
    # nearest representable magnitude; ties -> even mantissa code (RNE)
    d = np.abs(np.abs(scaled)[..., None] - mags)
    best = d.min(axis=-1, keepdims=True)
    tie_ok = np.isclose(d, best, rtol=0, atol=1e-12)
    even = (np.arange(8) & 1) == 0
    pref = np.where(tie_ok & even, 0, np.where(tie_ok, 1, 2))
    mag_code = np.argmin(pref * 16 + np.arange(8), axis=-1).astype(np.uint8)
    codes = mag_code | np.where(scaled < 0, 8, 0).astype(np.uint8)
    codes = codes.reshape(n, k)
    scales = (e + 127).astype(np.uint8)
    return pack_nibbles(codes, order), scales


# ---------------------------------------------------------------- hand-check

# Hand-computed 32-element block, used by test_mxfp4.py as an exact-match case.
# Codes elem 0..15 = 0x0..0xF  -> values [0,.5,1,1.5,2,3,4,6,-0,-.5,-1,-1.5,-2,-3,-4,-6]
# Codes elem 16..31 alternate 0x7 (6.0) at even, 0x0 (0.0) at odd index.
# Interleaved packing: bytes 0..7 = 0x10,0x32,0x54,0x76,0x98,0xBA,0xDC,0xFE; bytes 8..15 = 0x07.
# x[i] = i.
#   sum_{i<16} v_i*i = (0.5+2+4.5+8+15+24+42) - (4.5+10+16.5+24+39+56+90) = 96 - 240 = -144
#   sum_{i>=16} v_i*i = 6 * (16+18+...+30) = 6 * 184 = 1104
#   block dot = 960
# Row 0 scale 128 (x2)    -> 1920
# Row 1 scale 124 (x1/8)  -> 120
# Row 2 scale 127 (x1)    -> 960
# Row 3 scale 255 (NaN)   -> NaN
HAND_BYTES = np.array([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE] + [0x07] * 8, np.uint8)
HAND_SCALES = np.array([128, 124, 127, 255], np.uint8)
HAND_X = np.arange(32, dtype=np.float32)
HAND_Y = np.array([1920.0, 120.0, 960.0, np.nan], np.float32)


def hand_case():
    packed = np.tile(HAND_BYTES, (4, 1))
    scales = HAND_SCALES.reshape(4, 1)
    return packed, scales, HAND_X.copy(), HAND_Y.copy()


def _selftest():
    # LUT agrees with bit-field decode
    assert np.array_equal(E2M1_LUT.view(np.uint32), e2m1_decode_bits(np.arange(16)).view(np.uint32))
    # E8M0
    assert e8m0_to_f32(np.uint8(127)) == 1.0 and e8m0_to_f32(np.uint8(128)) == 2.0
    assert e8m0_to_f32(np.uint8(124)) == 0.125 and np.isnan(e8m0_to_f32(np.uint8(255)))
    assert e8m0_to_f32(np.uint8(0)) == np.float32(2.0 ** -127)
    # hand block
    packed, scales, x, y = hand_case()
    codes = unpack_nibbles(packed)
    assert list(codes[0, :16]) == list(range(16))
    assert list(codes[0, 16:]) == [7, 0] * 8
    assert np.array_equal(pack_nibbles(codes), packed)
    got = matvec_ref(x, packed, scales)
    assert np.array_equal(got[:3], y[:3]) and np.isnan(got[3]), got
    # pack/unpack roundtrip both orders
    rng = np.random.default_rng(0)
    c = rng.integers(0, 16, (8, 128), dtype=np.uint8)
    for o in (ORDER_INTERLEAVED, ORDER_SPLIT_HALF):
        assert np.array_equal(unpack_nibbles(pack_nibbles(c, o), o), c)
    # quantizer roundtrip: representable values survive exactly
    p, s, _ = random_mxfp4(8, 128, rng)
    w = dequant(p, s)
    p2, s2 = quantize_mxfp4(w)
    assert np.array_equal(dequant(p2, s2), w)
    print("mxfp4_ref selftest OK; hand block y =", got)


if __name__ == "__main__":
    _selftest()
