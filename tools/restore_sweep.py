#!/usr/bin/env python3
"""Serialized, frozen-snapshot Nano benchmarks. Run in the test checkout."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import struct
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "build/NemoEngine.app/Contents"
# Rotate treatment positions and reverse the middle ordering.
ORDERS = ((0, 75, 25, 100, 50), (50, 100, 0, 25, 75), (25, 50, 75, 0, 100))


def guard():
    def read(*cmd):
        return subprocess.check_output(cmd, text=True).strip()
    if read("sysctl", "-n", "kern.memorystatus_vm_pressure_level") != "1":
        raise RuntimeError("memory pressure")
    for row in read("ps", "-axo", "pid,rss,comm").splitlines()[1:]:
        pid, rss, cmd = row.split(None, 2)
        if int(rss) >= 6*1024*1024 or Path(cmd).name.lower() in {
                "nemo", "nemo_san", "llama-server", "llama-cli", "mlx_lm.generate", "ollama_llama_server"}:
            raise RuntimeError(f"busy with {pid} {Path(cmd).name}")
    return read("sysctl", "-n", "vm.swapusage")


def ids(events):
    first, = [e["first_token"] for e in events if e["ev"] == "phase" and e["name"] == "prefill"]
    return [first] + [t for e in events if e["ev"] == "token" for t in e["ids"]]


def events(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(a):
    if not __debug__:
        raise RuntimeError("run with Python assertions enabled")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    snap = a.snapshot.resolve()
    checksum = sha(snap)
    size, capacity, slots, entries = struct.unpack_from("<QQII", snap.read_bytes(), 32)
    assert (size, capacity, slots, entries) == (3342336, 25769410560, 7710, 7710)
    ref = ids(events(a.reference))[:a.tokens]
    assert len(ref) == a.tokens
    inputs = dict(snapshot=checksum, prompt=sha(a.prompt_file), helper=sha(APP / "Helpers/nemo"),
                  reference=sha(a.reference), n=a.prompt, tokens=a.tokens)
    for rep, order in enumerate(ORDERS, 1):
        for pct in order:
            tag = f"r{rep}-{pct}"
            log, summary, meta = [out / (tag + ext) for ext in (".jsonl", ".json", ".meta")]
            if meta.exists():
                assert json.loads(meta.read_text())["inputs"] == inputs and ids(events(log)) == ref
                continue
            if log.exists() or summary.exists():
                raise RuntimeError(f"review incomplete {tag} before repeating")
            cmd = [str(ROOT / "tools/realrun_lock.sh"), str(APP / "Helpers/nemo"), "bench",
                   "--weights-dir", str(a.weights.resolve()), "--kernels-dir", str(APP / "Resources"),
                   "--backend", "metal", "--arena-mb", "24576", "--ctx", "16384",
                   "--temp", "0", "--mtp", "off", "--prompt-file", str(a.prompt_file.resolve()),
                   "--prompt", str(a.prompt), "--tokens", str(a.tokens), "--arena-restore-pct", str(pct),
                   "--arena-warm-file", str(snap), "--arena-warm-save", "off",
                   "--log-level", "info", "--log-file", str(log), "--summary-file", str(summary)]
            before = guard()
            assert sha(snap) == checksum
            print("start", tag, flush=True)
            start_us = time.time_ns() // 1000
            start = time.monotonic()
            result = subprocess.run(cmd, env=dict(os.environ, REALRUN_WAIT="1"),
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            elapsed = time.monotonic() - start
            if result.returncode:
                raise RuntimeError(result.stdout[-800:])
            after = guard()
            ev = events(log)
            s = json.loads(summary.read_text())
            init, = [e for e in ev if e["ev"] == "init"]
            ar = init["arena"]
            assert ar["warm_ok"] and not ar["warm_missing"] and ar["warm_failed"] == 0
            assert ar["slots"] == slots and init["gpu_memory"]["arena_bytes"] == capacity and not ar["budget_clamped"]
            assert ar["warm_restore_pct"] == pct and ar["warm_entries"] == entries * pct // 100
            assert ar["warm_bytes"] == size * ar["warm_entries"] and ar["warm_reader_nocache"]
            assert (ar["mma_experts_active"], ar["prefetch_width"], init["prefill_block"]) == (16, 0, 1024)
            assert s["status"] == "ok" and not s["errors"] and not s["arena"]["io_errors"]
            assert not s["arena_warm"]["saved"] and sha(snap) == checksum
            assert s["prefilled_tokens"] == a.prompt and s["reused_tokens"] == 0
            assert s["generated_tokens"] == a.tokens and ids(ev) == ref
            meta.write_text(json.dumps(dict(inputs=inputs, pct=pct, rep=rep, start_us=start_us,
                                            elapsed=elapsed, before=before, after=after)))
            print(tag, "slots", ar["warm_entries"], "ready", round(init["t"]/1e6, 3),
                  "prefill", round(s["prefill_tok_s"], 1), "decode", round(s["decode_tok_s"], 1),
                  "wall", round(elapsed, 3), "IDs OK", flush=True)
            time.sleep(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("weights", "snapshot", "prompt-file", "reference", "out"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--prompt", type=int, default=8192)
    parser.add_argument("--tokens", type=int, default=256)
    run(parser.parse_args())
