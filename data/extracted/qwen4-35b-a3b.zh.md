# Qwen4-35B-A3B

> English: [qwen4-35b-a3b.md](./qwen4-35b-a3b.md)

*Schema 版本: 10*

_章节标题、字段名与样板文字译为中文；字段取值保留源材料原文（多为英文），以避免翻译引入偏差。术语解释见 [docs/glossary/](../../docs/glossary/)。_

## 概览

| | |
|---|---|
| 模型家族 | Qwen |
| 发布时间 | 2026-12 |
| 开放程度 | 开放权重 |
| 总参数量 | 35B (LM) + 20B n-gram embeddings + 2B MTP |
| 激活参数量 | 3B (LM) |

**变体策略（variant policy）：** Public weights inspected at c93e56b88723044caa5fb44d752795e41f7a0cc8; repository-creation month is used when no release date is stated in the model card. Apache-2.0 open multimodal checkpoint; Qwen4-Max is a separately hosted product. December 7 changes the MTP module while leaving main weights unchanged (card).

## 数据源

- <https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer_config.json>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/processor_config.json>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/generation_config.json>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/LICENSE>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/README-tokenizer.md>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/encoding_qwen4.py>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/chat_template.jinja>
- <https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B>

## 架构

### 骨干网络

| | |
|---|---|
| 层数 | 40 |
| 隐藏维度 | 2048 |
| 上下文窗口 | 1048576 |

### 注意力（hybrid）

| | |
|---|---|
| 变体 | hybrid |
| 头数 | 16 |
| KV 头数 | 2 |
| 头维度 | 256 |

**RoPE：** type=`mrope`, base=`10000000`

**混合注意力变体：**

| 名称 | 家族 | Q 头数 | KV 头数 | 头维度 | RoPE | 说明 |
|---|---|---|---|---|---|---|
| `gated_deltanet` | `linear_attention` | 16 | 16 | 128 | — | 32 value heads; conv kernel 4. |
| `qwen_sparse_attention` | `gqa` | 16 | 2 | 256 | — | 64 rotary dimensions; output gate sigmoid. |

**层模式：** (3 Gated DeltaNet + 1 Qwen Sparse Attention) × 10.

**稀疏注意力：**

| | |
|---|---|
| 类型 | `qsa` |
| 保留条目数（top-k） | 2048 |
| Indexer 头数 | 4 |
| Indexer 头维度 | 128 |
| KV 压缩比 | 4 (indexer key pooling) |

**选择规则：** 512 micro-blocks / 2048 tokens; indexer has 4 Q heads and 1 shared K head.

_说明：_ indexer_budget=2048; indexer_compress_ratio=4.

### FFN（moe）

**MoE：**

| | |
|---|---|
| 可路由专家数 | 256 |
| 每 token 激活专家数 | 8 |
| 共享专家数 | 1 |
| 单专家中间维度 | 512 |

**路由：** Config: router_aux_loss_coef=0.001

### 组件

| | |
|---|---|
| 激活函数 | SwiGLU (silu config; MoE) |
| 归一化 | RMSNorm (`rms_norm_eps=1e-06`) |

**Embedding 说明：** vocab_size=248320; tie_word_embeddings=False.

### 残差连接

| | |
|---|---|
| 类型 | `gated-residual` |
| 扩展因子（n_hc） | 4 |
| 求解迭代数 | [Unknown/Not Disclosed] |
| 动态参数化 | `[Unknown/Not Disclosed]` |

**约束：** [Unknown/Not Disclosed]

_说明：_ hc_count=4, hc_lowrank=256; the card names Gated Residual.

### 辅助模块

**MTP module**

| | |
|---|---|
| 用途 | `multi_token_prediction` |
| 是否随权重发布 | `True` |

**结构：** 1 layer; 2B parameters; multi-step training.

_说明：_ Updated December 7 without changing main model weights.

### 记忆模块

**N-gram embedding**

| | |
|---|---|
| 类型 | `ngram_embedding` |
| 参数量 | 20B |
| 注入层 | [2] |

**寻址方式：** Bigrams/trigrams (card); heads_per_ngram=8, ngram_size=3.

**表配置：** ngram_vocab_size_base=10000000; ple_embed_dim=2048; split_ngram_parts=128; conv kernel=4.

_说明：_ Parameter accounting is separate from the 35B LM and 2B MTP. The card states no extra accelerator-memory overhead but does not disclose the exact storage implementation.

### 并行 / 基础设施

[Unknown/Not Disclosed]

## 训练

| | |
|---|---|
| 优化器 | [Unknown/Not Disclosed] |
| 训练总 token 数 | [Unknown/Not Disclosed] |

**学习率调度：** [Unknown/Not Disclosed]

**数据配比说明：** [Unknown/Not Disclosed]

### 训练目标（next-token prediction 之外）

**Multi-Token Prediction (MTP)：**

| | |
|---|---|
| 深度（D） | [Unknown/Not Disclosed] |
| 损失权重调度 | [Unknown/Not Disclosed] |

_共享模块：_ mtp_use_dedicated_embeddings=false

### 对齐

**SFT：** [Unknown/Not Disclosed]

**RL 方法：** [Unknown/Not Disclosed]

**RLAIF：** `[Unknown/Not Disclosed]`

**推理模式（runtime 可切换）：**

| 名称 | 触发方式 | 描述 |
|---|---|---|
| `reasoning_effort=xhigh` | Pass reasoning_effort="xhigh". | Reasoning level xhigh. |
| `reasoning_effort=high` | Default. | Reasoning level high. |
| `reasoning_effort=low` | Pass reasoning_effort="low". | Reasoning level low. |
| `reasoning_effort=off` | Pass reasoning_effort="off". | Off disables thinking. |
| `preserved thinking` | preserve_thinking defaults to enabled (card). | Retains reasoning across turns. |

- **`reasoning_effort=xhigh`**
    - Kwargs：`reasoning_effort=xhigh`
- **`reasoning_effort=high`**
    - Kwargs：`reasoning_effort=high`
- **`reasoning_effort=low`**
    - Kwargs：`reasoning_effort=low`
- **`reasoning_effort=off`**
    - Kwargs：`reasoning_effort=off`
- **`preserved thinking`**
    - Kwargs：`preserve_thinking=true`

**推理强度（reasoning effort）：**

| | |
|---|---|
| API 参数 | `reasoning_effort` |
| 注入方式 | `system_message_instruction` |
| 刻度 | `discrete` |

| 档位 | 数值 | 默认 | 注入内容 | 说明 |
|---|---|---|---|---|
| `xhigh` | — |  | Reasoning effort is set to xhigh. | — |
| `high` | — | ✓ | Reasoning effort is set to high. | — |
| `low` | — |  | Reasoning effort is set to low. | — |
| `off` | — |  | Reasoning effort is set to off. | — |

**非法取值的处理：** The reference encoder raises ValueError for unsupported values and conflicting enable_thinking/reasoning_effort settings.

### 进阶

**自蒸馏：** [Unknown/Not Disclosed]

**混合精度：** [Unknown/Not Disclosed]

## 多模态

| | |
|---|---|
| 模态 | text, image, video |
| 融合方式 | `native_early` |

**融合方式说明：** Vision encoder and language backbone are shipped together in the conditional-generation checkpoint; projector shape comes from the config.

### 视觉编码器

| | |
|---|---|
| 架构 | qwen4_moe_vision |
| 层数 | 27 |
| 隐藏维度 | 1152 |
| 中间维度 | 4304 |
| 头数 | 16 |
| patch 大小 | 16 |
| 输入通道数 | 3 |
| 输出维度 → LM | 2048 |
| 空间合并大小 | 2 |
| 时序 patch 大小 | 2 |

_说明：_ Config:

### Vision token anchor（LM vocab ID）

| | |
|---|---|
| image_token_id | 248056 |
| video_token_id | 248057 |
| vision_start_token_id | 248053 |
| vision_end_token_id | 248054 |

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
| 配方 ID | native-mtp |

- [Model Overview / MTP](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md): Number of Parameters: 35B with 3B activated, plus 20B n-gram embedding and 2B MTP

**native-mtp:** Shipped Qwen4 MTP module

| | |
|---|---|
| 引擎算法 | [Unknown/Not Disclosed] |
| 草稿 token 数 | [Unknown/Not Disclosed] |
| token 计数参数 | [Unknown/Not Disclosed] |
| 配方默认开启 | [Unknown/Not Disclosed] |
| 引擎 | [Unknown/Not Disclosed] |
| 适用条件 | — |

## 推理执行规则

评估状态：documented

Only source-documented inference guidance is asserted.

### Shipped Qwen4 MTP module (`native-mtp`)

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

Card: one physical MTP layer trained with multiple steps; updated December 7 without changing main weights. No activation algorithm/default is inferred from the module.

**证据:**

- [Model Overview / MTP](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md): Number of Parameters: 35B with 3B activated, plus 20B n-gram embedding and 2B MTP

## 待解问题（open_questions）

- The release-specific pretraining token count, learning-rate schedule and full post-training recipe are not disclosed in the registered sources.
- The tokenizer reference distinguishes control-token IDs from ordinary text. The compatibility Jinja template can yield different IDs for the same formatted text; the reference encoder takes precedence.

---

_由 `data/extracted/qwen4-35b-a3b.json` 通过 `python -m llm_tech_matrix.extraction.render` 自动生成。请勿直接编辑此文件——修改 JSON 或渲染器。_
