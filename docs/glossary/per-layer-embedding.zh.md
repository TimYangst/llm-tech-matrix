# 逐层 token embedding

> English: [per-layer-embedding.md](./per-layer-embedding.md)

**Slug:** `per-layer-embedding`
**类别：** other
**一句话概括：** 在普通输入 embedding 之外，为各个解码层提供按 token ID 查表的特征。

## 概述

Gemma 4 用一个打包的 embedding 查表，再把每层对应的切片经过门控和投影送入隐藏流。这些查表参数增加容量，但不是按 top-k 路由的 MoE 专家。Nemotron Bolt E2B 继承的是 dense 骨干，5B total / 2B effective 不能理解成 MoE 的总参数与激活参数。

PLE 在不同模型中含义不完全一样：Qwen4 使用 bigram/trigram 寻址的逐层 n-gram embedding；Gemma 按 token ID 为每层提供输入。registry 将两种查表方式分开记录。

## 参考资料

- [固定版本 Gemma 4 实现](https://raw.githubusercontent.com/huggingface/transformers/4e572ec9c9b543a15b5cacdb775037f6d43ea845/src/transformers/models/gemma4/modeling_gemma4.py)
- [NVIDIA Bolt 模型卡](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16)

## 使用此技术的模型

| 模型                       | 变体 / 细节                                                                                                                                |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| nemotron-3.5-bolt-e2b-bf16 | Dense Gemma E2B; token-ID PLE width=256, vocab=262144; 5B total / 2B effective. [记录](../../data/extracted/nemotron-3.5-bolt-e2b-bf16.md) |

## 相关技术

- [GQA](./gqa.zh.md)
- [N-gram embedding](./ngram-embedding.zh.md)
