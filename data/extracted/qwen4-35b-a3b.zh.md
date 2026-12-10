# Qwen4-35B-A3B

> English: [qwen4-35b-a3b.md](./qwen4-35b-a3b.md)

*Schema 版本: 8*

_章节标题、字段名与样板文字译为中文；字段取值保留源材料原文（多为英文），以避免翻译引入偏差。术语解释见 [docs/glossary/](../../docs/glossary/)。_

## 概览

| | |
|---|---|
| 模型家族 | Qwen |
| 发布时间 | 2026-12 |
| 开放程度 | 开放权重 |
| 总参数量 | 35B main model + 20B n-gram embeddings + 2B MTP (model-card accounting) |
| 激活参数量 | 3B (main model; model-card rounded figure) |

**变体策略（variant policy）：** Apache-2.0 post-trained BF16 checkpoint; FP8 is a precision sibling, not another architecture. The pinned December revision includes the December 7 MTP update; the card says the main model weights were unchanged. Qwen4-Max is a separate hosted model. Counts for n-gram tables and MTP are retained separately rather than treating the 35B name as the complete checkpoint size.

## 数据源

- <https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/LICENSE>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/chat_template.jinja>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/encoding_qwen4.py>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer_config.json>
- <https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B>

## 架构

### 骨干网络

| | |
|---|---|
| 层数 | 40 |
| 隐藏维度 | 2048 |
| 上下文窗口 | 1048576 |

**上下文说明：** Native 1,048,576 positions in the checkpoint, matching the card; no inherited 262K/YaRN limit from Qwen3.8-Flash-Next.

### 注意力（hybrid）

| | |
|---|---|
| 变体 | hybrid |
| 头数 | 16 |
| KV 头数 | 2 |
| 头维度 | 256 |

**RoPE：** type=`mrope`, base=`10000000`

RoPE scaling：

```json
{
  "mrope_interleaved": true,
  "mrope_section": [
    11,
    11,
    10
  ],
  "partial_rotary_factor": 0.25,
  "rope_theta": 10000000,
  "rope_type": "default"
}
```

**混合注意力变体：**

| 名称 | 家族 | Q 头数 | KV 头数 | 头维度 | RoPE | 说明 |
|---|---|---|---|---|---|---|
| `gated_deltanet` | `linear_attention` | 16 | 16 | 128 | — | 32 value heads of width 128; convolution width 4; sigmoid output gate; recurrent state dtype float32. |
| `qwen_sparse_attention` | `sparse_softmax_attention` | 16 | 2 | 256 | Partial mRoPE: 64 rotary dimensions of 256. | — |

**层模式：** Ten repetitions of three Gated DeltaNet layers and one QSA layer: 30 linear + 10 sparse-attention layers.

**稀疏注意力：**

| | |
|---|---|
| 类型 | `qsa` |
| 保留条目数（top-k） | 2048 |
| Indexer 头数 | 4 |
| Indexer 头维度 | 128 |
| KV 压缩比 | 4 for indexer keys; core KV remains token-level. |

**选择规则：** Block-level indexer; budget 512 four-token blocks / 2048 tokens, as disclosed by the model card.

**训练配方：** [Unknown/Not Disclosed]

_说明：_ Indexer has one shared key head. Training details of the larger architecture preview are not assumed to be this release's recipe.

### FFN（moe）

**MoE：**

| | |
|---|---|
| 可路由专家数 | 256 |
| 每 token 激活专家数 | 8 |
| 共享专家数 | 1 |
| 单专家中间维度 | 512 |

**路由：** Eight routed plus one shared expert; router_aux_loss_coef=0.001. Full routing/training algorithm is not disclosed in these checkpoint sources.

### 组件

| | |
|---|---|
| 激活函数 | SiLU/SwiGLU MoE; sigmoid DeltaNet output gate. |
| 归一化 | RMSNorm, epsilon 1e-6. |

**Embedding 说明：** Vocabulary 248320; untied input/output embeddings. Reference tiktoken implementation distinguishes control-token IDs; the compatibility Jinja template may produce different token IDs.

### 残差连接

| | |
|---|---|
| 类型 | `gated-residual` |
| 扩展因子（n_hc） | 4 |
| 求解迭代数 | [Unknown/Not Disclosed] |
| 动态参数化 | `[Unknown/Not Disclosed]` |

_说明：_ Gated Residual with bottleneck rank 256 (hc_count=4, hc_lowrank=256); solver/constraint details are not disclosed for this checkpoint.

### 辅助模块

**Qwen4 MTP head**

| | |
|---|---|
| 用途 | `multi_token_prediction` |
| 是否随权重发布 | `True` |

**结构：** One full-attention layer (config.text_config.mtp); card reports 2B parameters and multi-step training.

_说明：_ One module layer does not disclose the number of additional supervised prediction steps.

### 记忆模块

**Per-layer n-gram embedding (PLE)**

| | |
|---|---|
| 类型 | `ngram_embedding` |
| 参数量 | 20B (rounded model-card figure) |
| 注入层 | [2] |

**寻址方式：** Bigram/trigram lookup; config ngram_size=3 and heads_per_ngram=8.

**表配置：** ngram_vocab_size_base=10000000; ple_embed_dim=2048; ple_conv_kernel_size=4; split_ngram_parts=128.

_说明：_ Kept separate from the 35B main model. No storage/offload or optimizer recipe is inferred from the earlier preview.

### 并行 / 基础设施

[Unknown/Not Disclosed]

## 训练

| | |
|---|---|
| 优化器 | [Unknown/Not Disclosed] |
| 训练总 token 数 | [Unknown/Not Disclosed] |

**学习率调度：** [Unknown/Not Disclosed]

### 训练目标（next-token prediction 之外）

**Multi-Token Prediction (MTP)：**

| | |
|---|---|
| 深度（D） | [Unknown/Not Disclosed] |
| 损失权重调度 | [Unknown/Not Disclosed] |

_共享模块：_ mtp_use_dedicated_embeddings=false; multi-step MTP training is stated in the card.

### 对齐

**SFT：** [Unknown/Not Disclosed]

**RL 方法：** [Unknown/Not Disclosed]

**RLAIF：** `[Unknown/Not Disclosed]`

**推理模式（runtime 可切换）：**

| 名称 | 触发方式 | 描述 |
|---|---|---|
| `xhigh` | reasoning_effort=xhigh | Published xhigh inference setting. |
| `high` | reasoning_effort=high (default) | Published high inference setting. |
| `low` | reasoning_effort=low | Published low inference setting. |
| `off` | reasoning_effort=off | Published off inference setting. |

- **`xhigh`**
    - Kwargs：`reasoning_effort=xhigh`
    - 推荐采样参数：`temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`
- **`high`**
    - Kwargs：`reasoning_effort=high`
    - 推荐采样参数：`temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`
- **`low`**
    - Kwargs：`reasoning_effort=low`
    - 推荐采样参数：`temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`
- **`off`**
    - Kwargs：`reasoning_effort=off`
    - 推荐采样参数：`temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`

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

**非法取值的处理：** Compatibility template rejects unsupported values and conflicting enable_thinking settings.

_说明：_ preserve_thinking defaults on. enable_thinking=false is equivalent to off. Reference encoding and compatibility template share the effort labels; their tokenization differs.

**Tool-call 协议：**

| | |
|---|---|
| 格式 | `xml-like` |
| 起始 token | `<tool_call>` |
| 结束 token | `</tool_call>` |
| 参数编码方式 | Nested <function=NAME> and <parameter=NAME> blocks in the released compatibility template. |

_说明：_ Reference encoding is preferred by the card; the Jinja path is for ecosystem compatibility.

### 进阶

**自蒸馏：** [Unknown/Not Disclosed]

**混合精度：** [Unknown/Not Disclosed]

## 多模态

| | |
|---|---|
| 模态 | text, image, video |
| 融合方式 | `native_early` |

**融合方式说明：** Language decoder and vision encoder ship together; native image/video understanding.

### 视觉编码器

| | |
|---|---|
| 架构 | Qwen4 vision transformer |
| 层数 | 27 |
| 隐藏维度 | 1152 |
| 中间维度 | 4304 |
| 头数 | 16 |
| patch 大小 | 16 |
| 输入通道数 | 3 |
| 输出维度 → LM | 2048 |
| 空间合并大小 | 2 |
| 时序 patch 大小 | 2 |

### Vision token anchor（LM vocab ID）

| | |
|---|---|
| image_token_id | 248056 |
| video_token_id | 248057 |
| vision_start_token_id | 248053 |
| vision_end_token_id | 248054 |

## 待解问题（open_questions）

- The checkpoint card does not disclose optimizer, learning-rate schedule, corpus token budget, data proportions, or detailed post-training stages. Do not inherit the Flash-Next preview recipe.
- MTP prediction depth/loss and n-gram optimizer/storage placement remain undisclosed.
- The card rounds main/active/n-gram/MTP counts; preserve its accounting rather than substituting a derived precise total.

---

_由 `data/extracted/qwen4-35b-a3b.json` 通过 `python -m llm_tech_matrix.extraction.render` 自动生成。请勿直接编辑此文件——修改 JSON 或渲染器。_
