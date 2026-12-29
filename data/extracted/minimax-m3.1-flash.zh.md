# MiniMax-M3.1-Flash

> English: [minimax-m3.1-flash.md](./minimax-m3.1-flash.md)

*Schema 版本: 10*

_章节标题、字段名与样板文字译为中文；字段取值保留源材料原文（多为英文），以避免翻译引入偏差。术语解释见 [docs/glossary/](../../docs/glossary/)。_

## 概览

| | |
|---|---|
| 模型家族 | MiniMax |
| 发布时间 | 2026-10 |
| 开放程度 | 开放权重 |
| 总参数量 | ~428B |
| 激活参数量 | 23B |

**变体策略（variant policy）：** Public weights inspected at ce7f4df87d2e05262f5775f373dac4772f134041; repository-creation month is used when no release date is stated in the model card. Released multimodal weights now present at the pinned revision, superseding the earlier hosted-only source snapshot. MiniMax Community License; precision variants are not separate architectures.

## 数据源

- <https://www.minimax.io/blog/minimax-m31f>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/raw/ce7f4df87d2e05262f5775f373dac4772f134041/README.md>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/raw/ce7f4df87d2e05262f5775f373dac4772f134041/config.json>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/raw/ce7f4df87d2e05262f5775f373dac4772f134041/chat_template.jinja>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/raw/ce7f4df87d2e05262f5775f373dac4772f134041/tokenizer_config.json>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/raw/ce7f4df87d2e05262f5775f373dac4772f134041/generation_config.json>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/raw/ce7f4df87d2e05262f5775f373dac4772f134041/LICENSE>
- <https://huggingface.co/api/models/MiniMaxAI/MiniMax-M3.1-Flash>
- <https://docs.sglang.io/cookbook/autoregressive/MiniMax/MiniMax-M3.1.md>

## 架构

### 骨干网络

| | |
|---|---|
| 层数 | 60 |
| 隐藏维度 | 6144 |
| 上下文窗口 | 1000000 |

**上下文说明：** Card: up to 1,000,000 tokens; config capacity 1,048,576. Serving memory and configuration bound usable context.

### 注意力（GQA）

| | |
|---|---|
| 变体 | GQA |
| 头数 | 64 |
| KV 头数 | 4 |
| 头维度 | 128 |

**RoPE：** type=`standard`, base=`10000000`

**注意力补充说明：** Per-head QK norm; Gemma-style norm; swigluoai, alpha=1.702 and clamp=7.0; partial RoPE factor=0.5.

**稀疏注意力：**

| | |
|---|---|
| 类型 | `msa` |
| 保留条目数（top-k） | 2048 |
| Indexer 头数 | 4 |
| Indexer 头维度 | 128 |
| KV 压缩比 | None (block selection) |

**选择规则：** Top-16 blocks of 128 tokens; max-pooled block scores plus 1 local block.

_说明：_ All 60 attention layers sparse. The first three full-attention layers of M3 are replaced (card).

### FFN（hybrid）

**Dense 中间维度：** `12288`

**MoE：**

| | |
|---|---|
| 可路由专家数 | 128 |
| 每 token 激活专家数 | 4 |
| 共享专家数 | 1 |
| 单专家中间维度 | 3072 |

**路由：** Config: scoring_func=sigmoid, routed_scaling_factor=2.0, use_routing_bias=True

**层划分：** First 3 dense FFNs; remaining 57 MoE (moe_layer_freq).

### 组件

| | |
|---|---|
| 激活函数 | swigluoai |
| 归一化 | RMSNorm (`rms_norm_eps=1e-06`) |

**Embedding 说明：** vocab_size=200064; tie_word_embeddings=False.

### 辅助模块

**DSpark draft head**

| | |
|---|---|
| 用途 | `speculative_decoding` |
| 是否随权重发布 | `True` |

_说明：_ Card: replaces the earlier EAGLE-like MTP approach. Draft dimensions are not disclosed in this config.

### 并行 / 基础设施

[Unknown/Not Disclosed]

## 训练

| | |
|---|---|
| 优化器 | [Unknown/Not Disclosed] |
| 训练总 token 数 | [Unknown/Not Disclosed] |

**学习率调度：** [Unknown/Not Disclosed]

**数据配比说明：** [Unknown/Not Disclosed]

### 对齐

**SFT：** [Unknown/Not Disclosed]

**RL 方法：** [Unknown/Not Disclosed]

**RLAIF：** `[Unknown/Not Disclosed]`

**推理强度（reasoning effort）：**

| | |
|---|---|
| API 参数 | `reasoning_effort` |
| 注入方式 | `typed_option_message` |
| 刻度 | `[Unknown/Not Disclosed]` |

**生效条件：** When a non-null reasoning_effort is passed.

**非法取值的处理：** Template inserts the value without validating levels.

_说明：_ Template emits <effort>VALUE</effort>; no supported level list or default is disclosed.

**Tool-call 协议：**

| | |
|---|---|
| 格式 | `xml-like` |
| 起始 token | `]<]minimax[>[<tool_call>` |
| 结束 token | `]<]minimax[>[</tool_call>` |
| 参数编码方式 | Namespaced invoke/parameter XML blocks; exact namespace prefix is taken from the template. |

### 进阶

**自蒸馏：** [Unknown/Not Disclosed]

**混合精度：** [Unknown/Not Disclosed]

### 量化（发布权重）

| | |
|---|---|
| 权重格式 | `fp4+fp8 mixed` |
| 激活格式 | `dynamic MXFP8` |
| 方法 | `qat` |
| 粒度 | attention 1 × 32 blocks; expert group_size=16 |

**作用范围：** Routed MoE experts use NVFP4; attention paths use MXFP8; ignored layers kept separately.

_说明：_ Config: quant_method=mxfp8, moe_quant_algo=NVFP4; card explicitly states quantization during training.

## 多模态

| | |
|---|---|
| 模态 | text, image, video |
| 融合方式 | `native_early` |

**融合方式说明：** Vision encoder and language backbone are shipped together in the conditional-generation checkpoint; projector shape comes from the config.

### 视觉编码器

| | |
|---|---|
| 架构 | clip_vision_model |
| 层数 | 32 |
| 隐藏维度 | 1280 |
| 中间维度 | 5120 |
| 头数 | 16 |
| patch 大小 | 14 |
| 输入通道数 | 3 |
| 输出维度 → LM | 6144 |
| 空间合并大小 | 2 |
| 时序 patch 大小 | 2 |

_说明：_ Config: image_size=672

### Vision token anchor（LM vocab ID）

| | |
|---|---|
| image_token_id | 200025 |
| video_token_id | 200026 |
| vision_start_token_id | [Unknown/Not Disclosed] |
| vision_end_token_id | [Unknown/Not Disclosed] |

## 推测解码：官方指导

| | |
|---|---|
| 评估状态 | documented |
| 模型是否默认开启 | [Unknown/Not Disclosed] |

Native draft design, framework algorithm name, physical module count, drafted-token count and recipe default are separate fields. No model-wide default-on behavior is inferred; hardware/workload-specific recipes can enable or disable speculation.

### dspark

| | |
|---|---|
| 草稿权重来源 | in_checkpoint |
| 草稿模型 | [Unknown/Not Disclosed] |
| 配方 ID | dspark-sglang |

Vendor card explicitly says DSpark replaces the earlier EAGLE-like MTP approach.

- [DSpark draft](https://docs.sglang.io/cookbook/autoregressive/MiniMax/MiniMax-M3.1.md): The checkpoint ships the DSpark draft in its own dspark/ subfolder.

### dflash

| | |
|---|---|
| 草稿权重来源 | separate_checkpoint |
| 草稿模型 | RadixArk/Minimax-M3.1-Flash-Dflash2 |
| 配方 ID | dflash2-sglang |

- [DFlash2 draft](https://docs.sglang.io/cookbook/autoregressive/MiniMax/MiniMax-M3.1.md): --speculative-algorithm DFLASH --speculative-draft-model-path RadixArk/Minimax-M3.1-Flash-Dflash2

**dspark-sglang:** Bundled DSpark auto-discovery

| | |
|---|---|
| 引擎算法 | DSPARK |
| 草稿 token 数 | [Unknown/Not Disclosed] |
| token 计数参数 | [Unknown/Not Disclosed] |
| 配方默认开启 | [Unknown/Not Disclosed] |
| 引擎 | sglang |
| 适用条件 | — |

| | |
|---|---|
| --speculative-algorithm | DSPARK |

**dflash2-sglang:** Separate DFlash2 draft

| | |
|---|---|
| 引擎算法 | DFLASH |
| 草稿 token 数 | [Unknown/Not Disclosed] |
| token 计数参数 | [Unknown/Not Disclosed] |
| 配方默认开启 | False |
| 引擎 | sglang |
| 适用条件 | Blackwell; no DP-Attention; colocated serving |

| | |
|---|---|
| --speculative-algorithm | DFLASH |
| --speculative-draft-model-path | RadixArk/Minimax-M3.1-Flash-Dflash2 |
| --speculative-use-block-verification | true |

## 推理执行规则

评估状态：documented

Only source-documented inference guidance is asserted.

### Bundled DSpark auto-discovery (`dspark-sglang`)

| | |
|---|---|
| 类型 | speculative_decoding |
| 阶段 | speculative_decode |
| 物理层 | — |
| Cycle | — |
| 操作 | speculative_draft, target_verification |
| Query 行 | — |
| 近似性 | [Unknown/Not Disclosed] |
| 训练适配 | [Unknown/Not Disclosed] |
| 来源范围 | engine |
| 实现状态 | reported_only |

Engine: sglang; hardware: [Unknown/Not Disclosed]

| | |
|---|---|
| --speculative-algorithm | DSPARK |

Without --speculative-draft-model-path the server discovers dspark/ in the model repo/local directory. H200 recipes start speculation off; enable DSpark from Balanced. Blackwell monokernel and PD paths have additional restrictions; no universal default is claimed.

**证据:**

- [DSpark draft](https://docs.sglang.io/cookbook/autoregressive/MiniMax/MiniMax-M3.1.md): The checkpoint ships the DSpark draft in its own dspark/ subfolder.

### Separate DFlash2 draft (`dflash2-sglang`)

| | |
|---|---|
| 类型 | speculative_decoding |
| 阶段 | speculative_decode |
| 物理层 | — |
| Cycle | — |
| 操作 | speculative_draft, target_verification |
| Query 行 | — |
| 近似性 | [Unknown/Not Disclosed] |
| 训练适配 | [Unknown/Not Disclosed] |
| 来源范围 | engine |
| 实现状态 | reported_only |

Engine: sglang; hardware: [Unknown/Not Disclosed]

| | |
|---|---|
| --speculative-algorithm | DFLASH |
| --speculative-draft-model-path | RadixArk/Minimax-M3.1-Flash-Dflash2 |
| --speculative-use-block-verification | true |

Conditions: Blackwell; no DP-Attention; colocated serving

Block verification accepts sampled draft proposals jointly. Not supported on H200 or the listed TP4 monokernel recipe.

**证据:**

- [DFlash2 draft](https://docs.sglang.io/cookbook/autoregressive/MiniMax/MiniMax-M3.1.md): --speculative-algorithm DFLASH --speculative-draft-model-path RadixArk/Minimax-M3.1-Flash-Dflash2

## 待解问题（open_questions）

- The release-specific pretraining token count, learning-rate schedule and full post-training recipe are not disclosed in the registered sources.
- The advertised 1,000,000-token context differs from max_position_embeddings=1,048,576. Canonical context uses the advertised 1,000,000 tokens; the larger config capacity is recorded as a note.

---

_由 `data/extracted/minimax-m3.1-flash.json` 通过 `python -m llm_tech_matrix.extraction.render` 自动生成。请勿直接编辑此文件——修改 JSON 或渲染器。_
