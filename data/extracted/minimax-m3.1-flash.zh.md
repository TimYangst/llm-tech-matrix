# MiniMax-M3.1-Flash

> English: [minimax-m3.1-flash.md](./minimax-m3.1-flash.md)

*Schema 版本: 8*

_章节标题、字段名与样板文字译为中文；字段取值保留源材料原文（多为英文），以避免翻译引入偏差。术语解释见 [docs/glossary/](../../docs/glossary/)。_

## 概览

| | |
|---|---|
| 模型家族 | MiniMax |
| 发布时间 | 2026-10 |
| 开放程度 | 开放权重 |
| 总参数量 | Approximately 428B |
| 激活参数量 | 23B |

**变体策略（variant policy）：** Official October 19 model launch; weights were promised later in that announcement and are now present in the pinned official repository. Date records model launch, not a verified first-public-weight date. Custom MiniMax community license. The checkpoint packages mixed-precision main weights and a separate dspark/ draft; hosted aliases are not additional records.

## 数据源

- <https://www.minimax.io/blog/minimax-m31f>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/resolve/ce7f4df87d2e05262f5775f373dac4772f134041/config.json>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/resolve/ce7f4df87d2e05262f5775f373dac4772f134041/README.md>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/resolve/ce7f4df87d2e05262f5775f373dac4772f134041/LICENSE>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/resolve/ce7f4df87d2e05262f5775f373dac4772f134041/chat_template.jinja>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/resolve/ce7f4df87d2e05262f5775f373dac4772f134041/configuration_minimax_m3_vl.py>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/resolve/ce7f4df87d2e05262f5775f373dac4772f134041/dspark/config.json>
- <https://huggingface.co/api/models/MiniMaxAI/MiniMax-M3.1-Flash>

## 架构

### 骨干网络

| | |
|---|---|
| 层数 | 60 |
| 隐藏维度 | 6144 |
| 上下文窗口 | 1048576 |

### 注意力（gqa）

| | |
|---|---|
| 变体 | gqa |
| 头数 | 64 |
| KV 头数 | 4 |
| 头维度 | 128 |

**RoPE：** type=`standard`, base=`10000000`

RoPE scaling：

```json
{
  "partial_rotary_factor": 0.5,
  "rotary_dim": 64
}
```

**注意力补充说明：** Per-head QK normalization; attention_output_gate=false. All 60 sparse_attention_freq entries are enabled.

**稀疏注意力：**

| | |
|---|---|
| 类型 | `msa` |
| 保留条目数（top-k） | 16 blocks x 128 tokens; sparse_local_block=1 (inclusion in top-k not established) |
| Indexer 头数 | 4 |
| Indexer 头维度 | 128 |

**选择规则：** MSA at every layer; max-scored block selection with sparse_topk_blocks=16 and sparse_block_size=128; sparse_local_block=1.

**训练配方：** [Unknown/Not Disclosed]

_说明：_ Config sparse_topk_blocks is a block count, not a token-top-k parameter. The unit-bearing string preserves the schema's selected-entry meaning; sparse_disable_index_value is enabled throughout.

### FFN（hybrid）

**Dense 中间维度：** `12288`

**MoE：**

| | |
|---|---|
| 可路由专家数 | 128 |
| 每 token 激活专家数 | 4 |
| 共享专家数 | 1 |
| 单专家中间维度 | 3072 |

**路由：** Sigmoid scores with routing bias; routed_scaling_factor=2.0.

**层划分：** First three layers dense, remaining 57 MoE; attention sparsity also applies to the first three dense-FFN layers.

### 组件

| | |
|---|---|
| 激活函数 | swigluoai with alpha=1.702 and limit=7.0. |
| 归一化 | RMSNorm epsilon 1e-6, use_gemma_norm=true; per-head QK norm. |

**Embedding 说明：** Vocabulary 200064; untied embeddings.

### 辅助模块

**DSpark draft**

| | |
|---|---|
| 用途 | `speculative_decoding` |
| 是否随权重发布 | `True` |

**结构：** Separate dspark/ config: 5 dense-FFN layers, width 6144, dense FFN 12288; block size 7, rank-256 Markov head; target layer IDs [3,17,31,45,59].

_说明：_ Replaces M3's earlier EAGLE-like MTP approach. Not five extra main-backbone layers.

### 并行 / 基础设施

[Unknown/Not Disclosed]

## 训练

| | |
|---|---|
| 优化器 | [Unknown/Not Disclosed] |
| 训练总 token 数 | [Unknown/Not Disclosed] |

**学习率调度：** [Unknown/Not Disclosed]

### 对齐

**SFT：** [Unknown/Not Disclosed]

**RL 方法：** [Unknown/Not Disclosed]

**RLAIF：** `[Unknown/Not Disclosed]`

**推理模式（runtime 可切换）：**

| 名称 | 触发方式 | 描述 |
|---|---|---|
| `low` | reasoning_effort=low | Published low inference setting. |
| `medium` | reasoning_effort=medium | Published medium inference setting. |
| `high` | reasoning_effort=high | Published high inference setting. |
| `xhigh` | reasoning_effort=xhigh | Published xhigh inference setting. |
| `max` | reasoning_effort=max | Published max inference setting. |

- **`low`**
    - Kwargs：`reasoning_effort=low`
    - 推荐采样参数：`temperature=1.0`, `top_p=0.95`
- **`medium`**
    - Kwargs：`reasoning_effort=medium`
    - 推荐采样参数：`temperature=1.0`, `top_p=0.95`
- **`high`**
    - Kwargs：`reasoning_effort=high`
    - 推荐采样参数：`temperature=1.0`, `top_p=0.95`
- **`xhigh`**
    - Kwargs：`reasoning_effort=xhigh`
    - 推荐采样参数：`temperature=1.0`, `top_p=0.95`
- **`max`**
    - Kwargs：`reasoning_effort=max`
    - 推荐采样参数：`temperature=1.0`, `top_p=0.95`

**推理强度（reasoning effort）：**

| | |
|---|---|
| API 参数 | `reasoning_effort` |
| 注入方式 | `prompt_prefix` |
| 刻度 | `discrete` |

| 档位 | 数值 | 默认 | 注入内容 | 说明 |
|---|---|---|---|---|
| `low` | — |  | <effort>low</effort> | — |
| `medium` | — |  | <effort>medium</effort> | — |
| `high` | — |  | <effort>high</effort> | — |
| `xhigh` | — |  | <effort>xhigh</effort> | — |
| `max` | — |  | <effort>max</effort> | — |

**非法取值的处理：** The Jinja template directly renders arbitrary supplied values; no membership check is present.

_说明：_ Adaptive thinking instructions are always included. No default effort is disclosed; the effort tag is omitted when neither reasoning_effort nor effort is provided.

**Tool-call 协议：**

| | |
|---|---|
| 格式 | `xml-like` |
| 起始 token | `]<]minimax[>[<tool_call>` |
| 结束 token | `]<]minimax[>[</tool_call>` |
| 参数编码方式 | Recursive XML element rendering for arguments, with MiniMax namespace prefixes. Null mapping values are omitted. |

### 进阶

**自蒸馏：** [Unknown/Not Disclosed]

**混合精度：** [Unknown/Not Disclosed]

### 量化（发布权重）

| | |
|---|---|
| 权重格式 | `nvfp4+mxfp8` |
| 激活格式 | `Dynamic MXFP8 on attention paths; MoE activation details undisclosed.` |
| 方法 | `qat` |
| 粒度 | Attention weight_block_size=[1,32]; MoE group_size=16, nvfp4-pack-quantized. |

**作用范围：** Routed MoE experts use NVFP4 (moe_quant_algo=NVFP4); attention paths use MXFP8. Routers, vision, projectors and embeddings appear in ignored_layers.

_说明：_ The bfloat16 top-level dtype is not a description of every stored weight. Exact deployment kernels are not independently evaluated.

## 多模态

| | |
|---|---|
| 模态 | text, image, video |
| 融合方式 | `native_early` |

**融合方式说明：** Dynamic-resolution image processing; patch merge 2x2 with temporal patch size 2.

### 视觉编码器

| | |
|---|---|
| 架构 | MiniMax vision transformer |
| 层数 | 32 |
| 隐藏维度 | 1280 |
| 中间维度 | 5120 |
| 头数 | 16 |
| patch 大小 | 14 |
| 输入通道数 | 3 |
| 输出维度 → LM | 6144 |
| 空间合并大小 | [Unknown/Not Disclosed] |
| 时序 patch 大小 | [Unknown/Not Disclosed] |

### Vision token anchor（LM vocab ID）

| | |
|---|---|
| image_token_id | 200025 |
| video_token_id | 200026 |
| vision_start_token_id | [Unknown/Not Disclosed] |
| vision_end_token_id | [Unknown/Not Disclosed] |

## 待解问题（open_questions）

- The first public weight-availability date is not established by the collected evidence; October refers to the launch announcement.
- Optimizer, training-token budget, data proportions, RL method and effort-training recipe remain undisclosed for this checkpoint.
- MSA specifies 16 blocks of 128 tokens and sparse_local_block=1. Whether the local block is included in the top-k budget requires a pinned implementation; no extra seventeenth block is asserted.

---

_由 `data/extracted/minimax-m3.1-flash.json` 通过 `python -m llm_tech_matrix.extraction.render` 自动生成。请勿直接编辑此文件——修改 JSON 或渲染器。_
