# NemoChonk-Flash-422B-A24B-Preview

> English: [nemochonk-flash-422b-a24b-preview.md](./nemochonk-flash-422b-a24b-preview.md)

*Schema 版本: 10*

_章节标题、字段名与样板文字译为中文；字段取值保留源材料原文（多为英文），以避免翻译引入偏差。术语解释见 [docs/glossary/](../../docs/glossary/)。_

## 概览

| | |
|---|---|
| 模型家族 | Mistral |
| 发布时间 | 2026-12 |
| 开放程度 | 开放权重 |
| 总参数量 | 422.1B |
| 激活参数量 | 24.1B |

**变体策略（variant policy）：** Public weights inspected at 5941d164b2d55751022d52304750b9878eafac29; repository-creation month is used when no release date is stated in the model card. Official product name is Mistral 5 Flash Preview; HF name is NemoChonk. Jointly pretrained with NVIDIA through the Nemotron Coalition. Mistral 5 Ecosystem Open-Weight License requires an agreement for Model-as-a-Service business or organizations above USD 1B annual revenue.

## 数据源

- <https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/raw/5941d164b2d55751022d52304750b9878eafac29/README.md>
- <https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/raw/5941d164b2d55751022d52304750b9878eafac29/params.json>
- <https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/raw/5941d164b2d55751022d52304750b9878eafac29/LICENSE.md>
- <https://huggingface.co/api/models/mistralai/NemoChonk-Flash-422B-A24B-Preview>

## 架构

### 骨干网络

| | |
|---|---|
| 层数 | 92 |
| 隐藏维度 | 5632 |
| 上下文窗口 | 1048576 |

### 注意力（hybrid）

| | |
|---|---|
| 变体 | hybrid |
| 头数 | 32 |
| KV 头数 | 1 |
| 头维度 | 256 |

**RoPE：** type=`none`, base=`[Unknown/Not Disclosed]`

**混合注意力变体：**

| 名称 | 家族 | Q 头数 | KV 头数 | 头维度 | RoPE | 说明 |
|---|---|---|---|---|---|---|
| `gdp` | `linear_attention` | 40 | 40 | 128 | — | GDP: 40 V heads × 64; num_householder=3; conv kernel=4; Mamba2-style output gate. |
| `sparse_mqa` | `mqa` | 32 | 1 | 256 | NoPE | Sparse MQA, not MLA; kv_lora_rank and q_lora_rank are null. |

**层模式：** Raw Megatron sublayer pattern: M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-

**稀疏注意力：**

| | |
|---|---|
| 类型 | `dsa` |
| 保留条目数（top-k） | 2048 |
| Indexer 头数 | 8 |
| Indexer 头维度 | 128 |

**选择规则：** Sparse-MQA indexer, top-2048; full DSA layers selected by the params sharing string.

_说明：_ fp8_indexer=true and fp8_kv_cache=true; sharing string retained in task notes, without inventing source/consumer-layer mappings.

### FFN（moe）

**MoE：**

| | |
|---|---|
| 可路由专家数 | 512 |
| 每 token 激活专家数 | 10 |
| 共享专家数 | 1 |
| 单专家中间维度 | 7168 |
| 路由专家潜空间维度 | 1536 |

**路由：** Config: renorm_strategy=NORMALIZED_SIGMOID, use_load_balancing_bias=True, router_bias_space=logit

### 组件

| | |
|---|---|
| 激活函数 | Squared ReLU, tanh clamp scale 16 |
| 归一化 | [Unknown/Not Disclosed] |

**Embedding 说明：** vocab_size=262144; tie_word_embeddings=False.

### 残差连接

| | |
|---|---|
| 类型 | `wide-residual` |
| 扩展因子（n_hc） | 3 |
| 求解迭代数 | [Unknown/Not Disclosed] |
| 动态参数化 | `[Unknown/Not Disclosed]` |

**约束：** [Unknown/Not Disclosed]

_说明：_ num_residuals=3; write_init_scale=0.01; retention init=0.999, max_forget=0.1. No Sinkhorn/mHC claim is made.

### 辅助模块

**MTP speculative decoder**

| | |
|---|---|
| 用途 | `multi_token_prediction` |
| 是否随权重发布 | `True` |

**结构：** 1 layer, depth=3 (params); 3-token speculative decoding (card).

### 并行 / 基础设施

[Unknown/Not Disclosed]

## 训练

| | |
|---|---|
| 优化器 | Muon; AdamW for GDP router (card Model Provenance). |
| 训练总 token 数 | [Unknown/Not Disclosed] |

**学习率调度：** [Unknown/Not Disclosed]

**数据配比说明：** From scratch; two-phase 70/30 data curriculum.

### 训练目标（next-token prediction 之外）

**Multi-Token Prediction (MTP)：**

| | |
|---|---|
| 深度（D） | 3 |
| 损失权重调度 | [Unknown/Not Disclosed] |

_共享模块：_ [Unknown/Not Disclosed]

### 对齐

**SFT：** [Unknown/Not Disclosed]

**RL 方法：** [Unknown/Not Disclosed]

**RLAIF：** `[Unknown/Not Disclosed]`

**推理模式（runtime 可切换）：**

| 名称 | 触发方式 | 描述 |
|---|---|---|
| `reasoning_effort=low` | Pass reasoning_effort='low'. | Reasoning level low. |
| `reasoning_effort=high` | Default (card). | Reasoning level high. |
| `reasoning_effort=max` | Pass reasoning_effort='max'. | Reasoning level max. |

- **`reasoning_effort=low`**
    - Kwargs：`reasoning_effort=low`
- **`reasoning_effort=high`**
    - Kwargs：`reasoning_effort=high`
- **`reasoning_effort=max`**
    - Kwargs：`reasoning_effort=max`

**推理强度（reasoning effort）：**

| | |
|---|---|
| API 参数 | `reasoning_effort` |
| 注入方式 | `other` |
| 刻度 | `discrete` |

| 档位 | 数值 | 默认 | 注入内容 | 说明 |
|---|---|---|---|---|
| `low` | — |  | [Unknown/Not Disclosed] | — |
| `high` | — | ✓ | [Unknown/Not Disclosed] | — |
| `max` | — |  | [Unknown/Not Disclosed] | — |

**生效条件：** Per-request levels; set explicitly as recommended by the card.

### 进阶

**自蒸馏：** [Unknown/Not Disclosed]

**混合精度：** MXFP8 pretraining (card); routed experts packaged in MXFP4.

### 量化（发布权重）

| | |
|---|---|
| 权重格式 | `mxfp4` |
| 激活格式 | `[Unknown/Not Disclosed]` |
| 方法 | `qat` |

**作用范围：** Routed experts: experts_fake_quant=mxfp4 and PackMxfp4RoutedExperts=true (params).

_说明：_ Attention/indexer uses FP8 flags; Nano also specifies 1×32 MXFP8 projection blocks. Method QAT is supported by experts_fake_quant; exact training-stage placement remains undisclosed.

## 多模态

| | |
|---|---|
| 模态 | text, image |
| 融合方式 | `native_early` |

**融合方式说明：** Vision encoder and patch_merge projector shipped in params; native image/text model (card).

### 视觉编码器

| | |
|---|---|
| 架构 | Pixtral-style vision encoder; exact training origin not disclosed in these preview sources. |
| 层数 | 30 |
| 隐藏维度 | 2048 |
| 中间维度 | 6144 |
| 头数 | 16 |
| patch 大小 | 14 |
| 输入通道数 | 3 |
| 输出维度 → LM | [Unknown/Not Disclosed] |
| 空间合并大小 | 2 |
| 时序 patch 大小 | [Unknown/Not Disclosed] |

_说明：_ Config: image_size=1540, mm_projector_id=patch_merge

### Vision token anchor（LM vocab ID）

| | |
|---|---|
| image_token_id | 10 |
| video_token_id | [Unknown/Not Disclosed] |
| vision_start_token_id | [Unknown/Not Disclosed] |
| vision_end_token_id | 13 |

## 推测解码：官方指导

| | |
|---|---|
| 评估状态 | documented |
| 模型是否默认开启 | [Unknown/Not Disclosed] |

Native draft design, framework algorithm name, physical module count, drafted-token count and recipe default are separate fields. No model-wide default-on behavior is inferred; hardware/workload-specific recipes can enable or disable speculation.

### mtp

| | |
|---|---|
| 草稿权重来源 | in_checkpoint |
| 草稿模型 | [Unknown/Not Disclosed] |
| 配方 ID | mtp-vllm-fork |

- [Serve the model](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/raw/5941d164b2d55751022d52304750b9878eafac29/README.md): Both checkpoints include 3-token MTP speculative decoding.

**mtp-vllm-fork:** Mistral-maintained vLLM MTP recipe

| | |
|---|---|
| 引擎算法 | mtp |
| 草稿 token 数 | 3 |
| token 计数参数 | --speculative-config:num_speculative_tokens |
| 配方默认开启 | [Unknown/Not Disclosed] |
| 引擎 | vllm |
| 适用条件 | — |

| | |
|---|---|
| --speculative-config | {"method": "mtp", "num_speculative_tokens": 3} |

## 推理执行规则

评估状态：documented

Only source-documented inference guidance is asserted.

### Mistral-maintained vLLM MTP recipe (`mtp-vllm-fork`)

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

Engine: vllm; hardware: [Unknown/Not Disclosed]

| | |
|---|---|
| --speculative-config | {"method": "mtp", "num_speculative_tokens": 3} |

Requires the Mistral-maintained Mistral5-NemoChonk-Preview fork in the card; this is not a current general-upstream support claim.

**证据:**

- [Serve the model](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/raw/5941d164b2d55751022d52304750b9878eafac29/README.md): Both checkpoints include 3-token MTP speculative decoding.

## 待解问题（open_questions）

- The release-specific pretraining token count, learning-rate schedule and full post-training recipe are not disclosed in the registered sources.
- The GDP linear-attention name and Householder count are disclosed, but its mathematical update is not specified by params.json alone.
- The wide-residual configuration is not sufficient to classify it as mHC or Qwen Gated Residual. It remains a separate named entry.
- params.n_layers counts Megatron sublayers; the hybrid pattern is retained verbatim. No Transformer-block count is inferred.
- No authoritative prompt template is shipped in these Mistral-format repositories; exact effort control tokens remain UNKNOWN; the card states high as default.

---

_由 `data/extracted/nemochonk-flash-422b-a24b-preview.json` 通过 `python -m llm_tech_matrix.extraction.render` 自动生成。请勿直接编辑此文件——修改 JSON 或渲染器。_
