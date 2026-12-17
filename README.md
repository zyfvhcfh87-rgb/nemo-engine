# nemo-engine

From-scratch Metal inference engine for **Mistral 5 Nano / NemoChonk-Nano-95B-A7B**
(95.2B total / 6.7B active MoE, MXFP4, 1M context), in the spirit of MacSeek's
one-model Metal engine: dense weights + KV + hot-expert arena resident in unified
memory, cold routed experts streamed from NVMe with prefetch.

Target hardware: Apple M5 Max, 64 GB unified memory, internal NVMe (~13-15 GB/s).

## Model facts (from the released `params.json`)

| Property | Value |
|---|---|
| Layers | 72 = 40 DSA sparse-attention + 32 GDP linear-attention (hybrid pattern) |
| MoE | 28 routed-MoE layers + MTP head; 512 experts top-10 + 1 shared/layer |
| Expert shape | latent 768 → hidden 4096 (low-rank): w1 `[4096, 768]` fp4, w2 `[768, 4096]` fp4 |
| Weight format | MXFP4, block 32, ue8m0 scales (`PackMxfp4RoutedExperts`); dense BF16/F32 |
| Attention | DSA: top-k 2048, 4 indexer heads × 128, fp8 indexer + fp8 KV; main KV 1 head × 256 |
| GDP | 24 qk heads × 128, 24 v heads × 64, conv kernel 4, mamba2 gate, softplus decay |
| Speculation | native MTP head, depth 3 (self-speculative decode, no draft model) |
| Vocab | 262,144 (n4-v6 tokenizer) — port required |
| Activations | fp8_e4m3 dynamic; attention projections quantized |
| Weights on disk | 63.3 GB (4 safetensors shards) at `~/Downloads/NemoChonkNano/`; converted: 13.7 GB dense + 49.6 GB experts |

## Native weight layout (produced by `converter/convert.py`)

```
weights/
  dense.bin      all non-routed-expert tensors; top-level first, then layer-major
  experts.bin    routed + MTP experts; layer-major, expert-major, the 4 tensors of
                 one expert contiguous → one pread per cold expert
  manifest.json  key → {file, offset, nbytes, dtype, shape, role, layer, expert}
                 + expert_ranges[layer][expert] = {off, n} (contiguous expert span)
```

All offsets 64 B-aligned. Encoding is preserved byte-for-byte (fp4 stays packed);
the converter only re-lays-out and indexes. Rationale: dense.bin stays fully
resident (mmap), experts.bin is the streaming surface (arena + prefetch read
whole-expert spans).

## Usage

```bash
# census of the source shards
python3 converter/convert.py --src ~/Downloads/NemoChonkNano/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL --out weights --inspect

# full conversion (~57 GB read + write)
python3 converter/convert.py --src <shard dir> --out weights

# spot-check sampled tensors byte-identical against source
python3 converter/convert.py --src <shard dir> --out weights --verify 8
```

## Kernel worklist (critical path first)

1. MXFP4 dequant matvec (block 32, ue8m0) — resident bf16/fp8 expand + streamed raw fp4
2. Router top-10 sigmoid + expert prefetch (predict next layer's experts, MacSeek-style)
3. DSA: fp8 indexer scores → top-2048 selection → sparse MQA attention over fp8/int4 KV
4. GDP linear attention: delta-rule state + conv-k4 + softplus decay (O(1) state/layer)
5. MTP self-speculation loop (3-token draft from the native head)
6. n4-v6 tokenizer (262k vocab)
7. Vision encoder (30 layers) — last, text path first

## References

- Model card: https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview
- Reference impl (CUDA): https://github.com/mistral/Mistral5-NemoChonk-Preview
- llama.cpp support (golden-reference oracle once merged): ggml-org/llama.cpp#35027, PRs #35028, #35025
- Engine precedent: https://github.com/arnavprabhu/MacSeek (DeepSeek-V4.1-Flash on 64 GB)