# Cross-layer KV sharing (CLA / YOCO)

> 中文版：[cross-layer-kv-sharing.zh.md](./cross-layer-kv-sharing.zh.md)

**Slug:** `cross-layer-kv-sharing`
**Category:** attention
**One-line:** Let later layers consume keys and values computed by earlier layers, reducing duplicated KV storage.

## Description

CLA and YOCO both reuse KV across depth, but have different producer/consumer topologies. CLA shares between selected layers; YOCO builds reusable KV in a self-decoder for subsequent consumers. Neither mechanism should be confused with sharing only the sparse indexer.

Mistral Large 4 retained YOCO sharing among its original second-half global layers after removing SWA and CLA. Its final config identifies each KV producer through kv_source_layers. Gemma-derived Nemotron Bolt separately exposes num_kv_shared_layers=20. Always record the release-specific relation rather than treating all sharing as the same topology.

## Reference materials

- [CLA paper](https://arxiv.org/abs/2405.12981)
- [YOCO paper](https://arxiv.org/abs/2405.05254)
- [Mistral report](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/assets/technical_report.pdf)

## Used by

| Model                      | Variation / details                                                                                                                             |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| mistral-large-4-1t-a52b    | Retained YOCO with explicit kv_source_layers; removed CLA is not counted as adoption. [Record](../../data/extracted/mistral-large-4-1t-a52b.md) |
| nemotron-3.5-bolt-e2b-bf16 | Gemma-derived KV sharing; num_kv_shared_layers=20. [Record](../../data/extracted/nemotron-3.5-bolt-e2b-bf16.md)                                 |

## Related techniques

- [GQA](./gqa.md)
- [N-gram embedding](./ngram-embedding.md)
