# Mamba-2 状态空间层

> English: [mamba2.md](./mamba2.md)

**Slug:** `mamba2`
**类别：** attention
**一句话概括：** 用选择性的循环状态保存序列信息，并可与注意力层交错，循环状态的存储不随序列长度线性增长。

## 概述

Mamba-2 是 Dao 与 Gu 在 state space duality 论文中提出的状态空间架构。混合模型可以交错使用循环块、注意力块和 MoE 块；不能把总块数直接理解为标准 Transformer 的层数。

Nemotron 3.5 Super VL 的 88 个块分别是 40 个 Mamba-2、40 个 MoE、8 个注意力块。Mamba 的状态维度和头数属于循环路径，不能用来填 GQA 的头维度。

## 参考资料

- [原始论文](https://arxiv.org/abs/2405.21060)
- [NVIDIA 模型卡](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16)

## 使用此技术的模型

| 模型                                 | 变体 / 细节                                                                                                                                            |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| nemotron-3.5-super-vl-120b-a12b-bf16 | 40 Mamba-2 / 40 MoE / 8 attention blocks; state_size=128, heads=128, head_dim=64. [记录](../../data/extracted/nemotron-3.5-super-vl-120b-a12b-bf16.md) |

## 相关技术

- [GQA](./gqa.zh.md)
- [N-gram embedding](./ngram-embedding.zh.md)
