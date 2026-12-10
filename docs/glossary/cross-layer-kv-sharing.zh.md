# 跨层 KV 共享（CLA / YOCO）

> English: [cross-layer-kv-sharing.md](./cross-layer-kv-sharing.md)

**Slug:** `cross-layer-kv-sharing`
**类别：** attention
**一句话概括：** 后面的层复用前面层算出的 K/V，减少重复的 KV 投影与缓存。

## 概述

CLA 和 YOCO 都沿网络深度复用 KV，但生产者和消费者的拓扑不同。CLA 在选定层之间共享；YOCO 先建立可复用 KV，再让后续层读取。两者也不同于只共享稀疏注意力索引器。

Mistral Large 4 移除 SWA 与 CLA 后，仍在原来后半段的全局层保留 YOCO；最终 kv_source_layers 给出具体来源。Gemma 派生的 Nemotron Bolt 则另有 num_kv_shared_layers=20。记录时要保留具体版本的共享关系，不能只写一个泛泛的“共享”。

## 参考资料

- [CLA 论文](https://arxiv.org/abs/2405.12981)
- [YOCO 论文](https://arxiv.org/abs/2405.05254)
- [Mistral 报告](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/assets/technical_report.pdf)

## 使用此技术的模型

| 模型                       | 变体 / 细节                                                                                                                 |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| mistral-large-4-1t-a52b    | 保留 YOCO；精确来源见 kv_source_layers；未将已移除的 CLA 计为采用。 [记录](../../data/extracted/mistral-large-4-1t-a52b.md) |
| nemotron-3.5-bolt-e2b-bf16 | Gemma 派生 KV 共享；num_kv_shared_layers=20。 [记录](../../data/extracted/nemotron-3.5-bolt-e2b-bf16.md)                    |

## 相关技术

- [GQA](./gqa.zh.md)
- [N-gram embedding](./ngram-embedding.zh.md)
