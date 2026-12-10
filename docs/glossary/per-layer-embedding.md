# Per-layer token embeddings

> 中文版：[per-layer-embedding.zh.md](./per-layer-embedding.zh.md)

**Slug:** `per-layer-embedding`
**Category:** other
**One-line:** Add token-ID lookup features to individual decoder layers, separately from the ordinary input embedding.

## Description

Gemma 4 supplies per-layer token features through a packed embedding lookup, then gates and projects each layer's slice into its hidden stream. These lookup parameters contribute capacity without being a bank of top-k routed MoE experts. Nemotron Bolt E2B inherits this dense backbone, so its 5B total / 2B effective terminology must not be read as an MoE parameter pair.

The acronym PLE is overloaded: Qwen4 uses per-layer n-gram embeddings, addressed by bigrams/trigrams. Gemma's per-layer token-ID input uses a different addressing rule. The registry keeps the two techniques separate.

## Reference materials

- [Pinned Gemma 4 implementation](https://raw.githubusercontent.com/huggingface/transformers/4e572ec9c9b543a15b5cacdb775037f6d43ea845/src/transformers/models/gemma4/modeling_gemma4.py)
- [NVIDIA Bolt card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16)

## Used by

| Model                      | Variation / details                                                                                                                          |
| -------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| nemotron-3.5-bolt-e2b-bf16 | Dense Gemma E2B; token-ID PLE width=256, vocab=262144; 5B total / 2B effective. [Record](../../data/extracted/nemotron-3.5-bolt-e2b-bf16.md) |

## Related techniques

- [GQA](./gqa.md)
- [N-gram embedding](./ngram-embedding.md)
