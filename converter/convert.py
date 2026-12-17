#!/usr/bin/env python3
"""Convert NemoChonk Nano (Mistral 5 Nano) safetensors shards into the nemo-engine
native weight layout.

Source: consolidated-0000X-of-00004.safetensors (MXFP4-packed experts in U8,
dense tensors BF16/F32), per consolidated.safetensors.index.json.

Output (nemo-engine native layout, all offsets 64B-aligned):
  weights/dense.bin    every non-routed-expert tensor, grouped top-level -> layer-major
  weights/experts.bin  routed + MTP experts, layer-major then expert-major, with the
                       four tensors of one expert contiguous (w1, w1_scale, w2, w2_scale)
                       so a cold expert is a single pread for the streaming engine
  weights/manifest.json  key -> {file, offset, nbytes, dtype, shape, role, layer, expert}
                       plus per-expert contiguous ranges

Encoding is preserved byte-for-byte (MXFP4 stays packed); this tool only re-lays-out
and indexes. Pure stdlib: manual safetensors reader (header JSON + data_offsets).

Usage:
  convert.py --src <shard dir> --out <weights dir> --inspect
  convert.py --src <shard dir> --out <weights dir>
  convert.py --src ... --out ... --verify 8
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import struct
import sys
from pathlib import Path

ALIGN = 64
DT_SIZE = {"F32": 4, "F16": 2, "BF16": 2, "U8": 1, "I8": 1,
           "F8_E4M3": 1, "F8_E5M2": 1, "I32": 4, "I64": 8, "F64": 8}
# order of the four tensors inside one expert
EXPERT_PART_ORDER = {"w1.weight": 0, "w1.weight_scale": 1, "w2.weight": 2, "w2.weight_scale": 3}


def read_header(fh):
    """Return (header dict, data-section base offset)."""
    fh.seek(0)
    n = struct.unpack("<Q", fh.read(8))[0]
    return json.loads(fh.read(n)), 8 + n


def role_of(key: str) -> str:
    if key.startswith("layers.") and ".experts." in key:
        return "expert"
    if key.startswith("mtp_layers.") and ".experts." in key:
        return "mtp_expert"
    return "dense"


def layer_of(key: str) -> int:
    parts = key.split(".")
    if parts[0] == "layers":
        return int(parts[1])
    if parts[0] == "mtp_layers":
        return 72  # MTP head sits after the 72 backbone layers
    return -1  # top-level (embeddings, output, final norms)


def expert_of(key: str):
    if ".experts." in key:
        return int(key.split(".experts.", 1)[1].split(".", 1)[0])
    return None


def expert_part_order(key: str) -> int:
    for suffix, order in EXPERT_PART_ORDER.items():
        if key.endswith(suffix):
            return order
    return 9


def load_plan(src: Path, shard_limit: int | None):
    index = json.load(open(src / "consolidated.safetensors.index.json"))["weight_map"]
    shards = sorted({index[k] for k in index})
    if shard_limit:
        shards = shards[:shard_limit]
    plan = []  # (key, shard, dtype, shape, data_off0, data_off1)
    for shard in shards:
        with open(src / shard, "rb") as fh:
            header, base = read_header(fh)
        for key, meta in header.items():
            if key == "__metadata__" or "shape" not in meta:
                continue
            if key not in index:
                continue
            start, end = meta["data_offsets"]
            plan.append((key, shard, meta["dtype"], meta["shape"], base + start, base + end))
    return plan


def inspect(plan):
    from collections import Counter
    roles = Counter(role_of(k) for k, *_ in plan)
    dtypes = Counter((role_of(k), d) for k, _, d, *_ in plan)
    nbytes = {}
    for k, _, d, shape, a, b in plan:
        nbytes[role_of(k)] = nbytes.get(role_of(k), 0) + (b - a)
    print(f"tensors: {len(plan)}  roles: {dict(roles)}")
    print("bytes per role:", {r: round(n / 1e9, 2) for r, n in nbytes.items()}, "GB")
    print("dtype x role:", {f"{r}/{d}": c for (r, d), c in dtypes.items()})
    layers = sorted({layer_of(k) for k, *_ in plan if role_of(k) == "expert"})
    print(f"MoE layers with routed experts: {layers}")
    mtp_exp = sorted({expert_of(k) for k, *_ in plan if role_of(k) == "mtp_expert"})
    print(f"MTP experts: {len(mtp_exp)}")


def convert(src: Path, out: Path, shard_limit: int | None = None):
    plan = load_plan(src, shard_limit)
    out.mkdir(parents=True, exist_ok=True)
    dense = sorted(
        [t for t in plan if role_of(t[0]) == "dense"],
        key=lambda t: (layer_of(t[0]), t[0]),
    )
    experts = sorted(
        [t for t in plan if role_of(t[0]) in ("expert", "mtp_expert")],
        key=lambda t: (layer_of(t[0]), expert_of(t[0]), expert_part_order(t[0]), t[0]),
    )

    manifest = {
        "format": "nemo-weights-v1",
        "model": "NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL",
        "align": ALIGN,
        "files": {"dense": "dense.bin", "experts": "experts.bin"},
        "tensors": {},
        "expert_ranges": {},
    }
    handles = {"dense": open(out / "dense.bin", "wb"), "experts": open(out / "experts.bin", "wb")}
    cursor = {"dense": 0, "experts": 0}
    expert_cur = {}  # layer -> start offset of current expert group

    def emit(key, shard, dtype, shape, a, b, bucket):
        fh = handles[bucket]
        pos = cursor[bucket]
        pad = (ALIGN - pos % ALIGN) % ALIGN
        if pad:
            fh.write(b"\0" * pad)
            pos += pad
        with open(src / shard, "rb") as sf:
            sf.seek(a)
            remaining = b - a
            while remaining:
                chunk = sf.read(min(1 << 22, remaining))
                if not chunk:
                    raise IOError(f"short read on {key}")
                fh.write(chunk)
                remaining -= len(chunk)
        manifest["tensors"][key] = {
            "f": bucket, "off": pos, "n": b - a, "dt": dtype, "shape": shape,
            "role": role_of(key), "layer": layer_of(key), "expert": expert_of(key),
        }
        cursor[bucket] = pos + (b - a)
        if bucket == "experts":
            lay = layer_of(key)
            ex = expert_of(key)
            gkey = f"{lay}:{ex}"
            if gkey not in expert_cur:
                expert_cur[gkey] = pos
                manifest["expert_ranges"].setdefault(str(lay), {})[str(ex)] = {"off": pos, "n": 0}
            rng = manifest["expert_ranges"][str(lay)][str(ex)]
            rng["n"] = cursor["experts"] - expert_cur[gkey]

    total = len(dense) + len(experts)
    for i, t in enumerate(dense + experts, 1):
        emit(*t, bucket="dense" if role_of(t[0]) == "dense" else "experts")
        if i % 2000 == 0 or i == total:
            print(f"\rconverted {i}/{total}", end="", flush=True)
    for fh in handles.values():
        fh.close()
    print()
    manifest["stats"] = {
        "dense_bytes": cursor["dense"], "experts_bytes": cursor["experts"],
        "n_tensors": len(manifest["tensors"]),
    }
    with open(out / "manifest.json", "w") as fh:
        json.dump(manifest, fh)
    # carry the model config + tokenizer next to the weights so the engine dir is self-contained
    for extra in ("params.json", "tekken.json"):
        if (src / extra).exists():
            shutil.copyfile(src / extra, out / extra)
    print(f"wrote dense.bin {cursor['dense']/1e9:.2f} GB, experts.bin {cursor['experts']/1e9:.2f} GB, "
          f"{len(manifest['tensors'])} tensors")


def verify(src: Path, out: Path, n: int):
    manifest = json.load(open(out / "manifest.json"))
    index = json.load(open(src / "consolidated.safetensors.index.json"))["weight_map"]
    keys = random.Random(42).sample(list(manifest["tensors"]), n)
    shard_cache = {}
    ok = 0
    for key in keys:
        meta = manifest["tensors"][key]
        shard = index[key]
        if shard not in shard_cache:
            with open(src / shard, "rb") as fh:
                header, base = read_header(fh)
            shard_cache[shard] = (header, base)
        header, base = shard_cache[shard]
        start, end = header[key]["data_offsets"]
        with open(src / shard, "rb") as fh:
            fh.seek(base + start)
            want = fh.read(end - start)
        with open(out / manifest["files"][meta["f"]], "rb") as fh:
            fh.seek(meta["off"])
            got = fh.read(meta["n"])
        if got == want:
            ok += 1
        else:
            print(f"MISMATCH {key}")
    print(f"verified {ok}/{n} sampled tensors byte-identical")
    return ok == n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--shards", type=int, default=None, help="limit shards (testing)")
    ap.add_argument("--verify", type=int, default=0)
    args = ap.parse_args()
    if args.inspect:
        inspect(load_plan(args.src, args.shards))
        return
    if args.verify:
        sys.exit(0 if verify(args.src, args.out, args.verify) else 1)
    convert(args.src, args.out)


if __name__ == "__main__":
    main()