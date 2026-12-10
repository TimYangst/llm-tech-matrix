# Kimi K3.1 Pro

> English: [kimi-k3.1-pro.md](./kimi-k3.1-pro.md)

*Schema 版本: 8*

_章节标题、字段名与样板文字译为中文；字段取值保留源材料原文（多为英文），以避免翻译引入偏差。术语解释见 [docs/glossary/](../../docs/glossary/)。_

## 概览

| | |
|---|---|
| 模型家族 | Kimi |
| 发布时间 | 2026-11 |
| 开放程度 | 开放权重 |
| 总参数量 | 2.8T |
| 激活参数量 | 104B |

**变体策略（variant policy）：** Open Kimi-K3.1-Pro checkpoint under its custom Kimi K3.1 Pro license. Highspeed is a hosted offering; no separate Highspeed weights are established by these sources. Post-trained from Kimi K3, with a documented attention change: 24 Gated MLA layers become Gated DSA. API launch promises weights by November 4; the current official repository includes weight shards.

## 数据源

- <https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/config.json>
- <https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/README.md>
- <https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/LICENSE>
- <https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/encoding_k3.py>
- <https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/configuration_kimi_k3.py>
- <https://huggingface.co/api/models/moonshotai/Kimi-K3.1-Pro>
- <https://www.kimi.ai/blog/kimi-k3-1-pro>

## 架构

### 骨干网络

| | |
|---|---|
| 层数 | 93 |
| 隐藏维度 | 7168 |
| 上下文窗口 | 1048576 |

### 注意力（hybrid）

| | |
|---|---|
| 变体 | hybrid |
| 头数 | 96 |
| KV 头数 | [Unknown/Not Disclosed] |
| 头维度 | [Unknown/Not Disclosed] |

**RoPE：** type=`none`, base=`[Unknown/Not Disclosed]`

**MLA 特有字段：**

| | |
|---|---|
| kv_lora_rank | 512 |
| q_lora_rank | 1536 |
| qk_nope_head_dim | 128 |
| qk_rope_head_dim | 64 |
| v_head_dim | 128 |

**混合注意力变体：**

| 名称 | 家族 | Q 头数 | KV 头数 | 头维度 | RoPE | 说明 |
|---|---|---|---|---|---|---|
| `kda` | `linear_attention` | 96 | [Unknown/Not Disclosed] | 128 | — | 69 KDA layers; short_conv_kernel_size=4, gate_lower_bound=-5, full-rank gate. |
| `gated_mla` | `mla` | 96 | [Unknown/Not Disclosed] | [Unknown/Not Disclosed] | — | 24 Gated DSA layers: latent attention plus sparse indexer; mla_use_nope=true, mla_use_output_gate=true. |

**层模式：** One-based config: KDA at layers 1-3, then a Gated DSA layer every fourth layer through 92, plus final layer 93. Total 69 KDA + 24 Gated DSA.

**稀疏注意力：**

| | |
|---|---|
| 类型 | `dsa` |
| 保留条目数（top-k） | 2048 |
| Indexer 头数 | 32 |
| Indexer 头维度 | 128 |

**选择规则：** Gated DSA on the 24 full-attention positions, selecting top-2048 entries.

_说明：_ index_rope_dim=0, index_k_norm_type=layernorm, index_topk_freq=1. Config retains a 64-dim qk_rope_head_dim but explicitly enables NoPE.

### FFN（hybrid）

**Dense 中间维度：** `33792`

**MoE：**

| | |
|---|---|
| 可路由专家数 | 896 |
| 每 token 激活专家数 | 16 |
| 共享专家数 | 2 |
| 单专家中间维度 | 3072 |
| 路由专家潜空间维度 | 3584 |

**路由：** Sigmoid routing; topk_method=noaux_tc; probabilities renormalized. Exact load-balancing training loss is not disclosed for this refresh.

**层划分：** First FFN dense, remaining 92 use latent MoE.

### 组件

| | |
|---|---|
| 激活函数 | SiTU-GLU; activation_situ_beta=4, activation_situ_linear_beta=25. |
| 归一化 | RMSNorm epsilon 1e-5; latent_moe_use_norm=true; DSA indexer keys use LayerNorm. |

**Embedding 说明：** 163840 padded vocabulary in config (card rounds to 160K); untied embeddings.

### 残差连接

| | |
|---|---|
| 类型 | `attnres` |
| 扩展因子（n_hc） | [Unknown/Not Disclosed] |
| 求解迭代数 | [Unknown/Not Disclosed] |
| 动态参数化 | `[Unknown/Not Disclosed]` |

_说明：_ Checkpoint exposes attn_res_block_size=12. Detailed K3 pretraining residual implementation is not re-extracted here.

### 并行 / 基础设施

[Unknown/Not Disclosed]

## 训练

| | |
|---|---|
| 优化器 | [Unknown/Not Disclosed] |
| 训练总 token 数 | [Unknown/Not Disclosed] |

**学习率调度：** [Unknown/Not Disclosed]

**数据配比说明：** Vendor describes removing cyber-related content from mid-training and RL data for the open-weight release, while retaining general coding tasks. No domain proportions are disclosed.

### 对齐

**SFT：** [Unknown/Not Disclosed]

**RL 方法：** Large-scale joint reinforcement learning across hundreds of downstream domains; precise algorithm is undisclosed for K3.1 Pro.

**RLAIF：** `[Unknown/Not Disclosed]`

**推理模式（runtime 可切换）：**

| 名称 | 触发方式 | 描述 |
|---|---|---|
| `low` | reasoning_effort=low | Published low inference setting. |
| `high` | reasoning_effort=high | Published high inference setting. |
| `max` | reasoning_effort=max (default) | Published max inference setting. |

- **`low`**
    - Kwargs：`reasoning_effort=low`
    - 推荐采样参数：`temperature=1.0`, `top_p=0.95`
- **`high`**
    - Kwargs：`reasoning_effort=high`
    - 推荐采样参数：`temperature=1.0`, `top_p=0.95`
- **`max`**
    - Kwargs：`reasoning_effort=max`
    - 推荐采样参数：`temperature=1.0`, `top_p=0.95`

**推理强度（reasoning effort）：**

| | |
|---|---|
| API 参数 | `reasoning_effort` |
| 注入方式 | `typed_option_message` |
| 刻度 | `discrete` |

| 档位 | 数值 | 默认 | 注入内容 | 说明 |
|---|---|---|---|---|
| `low` | — |  | `thinking_effort` guides on how much to think in your thinking channel (not including the response channel), supported values include `low`, `medium`, `high`, and `max`.<br>Now the system is invoked with `thinking_effort=low`. | — |
| `high` | — |  | `thinking_effort` guides on how much to think in your thinking channel (not including the response channel), supported values include `low`, `medium`, `high`, and `max`.<br>Now the system is invoked with `thinking_effort=high`. | — |
| `max` | — | ✓ | `thinking_effort` guides on how much to think in your thinking channel (not including the response channel), supported values include `low`, `medium`, `high`, and `max`.<br>Now the system is invoked with `thinking_effort=max`. | — |

**非法取值的处理：** Official encoder asserts membership in {low, high, max} when thinking is enabled.

_说明：_ API parameter reasoning_effort maps to encoder kwarg thinking_effort. The injected explanation mentions medium, but the actual accepted set excludes it. API default max; encoder omits the option when no thinking_effort is passed. Preserve full assistant reasoning_content and tool_calls across turns.

### 进阶

**自蒸馏：** [Unknown/Not Disclosed]

**混合精度：** [Unknown/Not Disclosed]

### 量化（发布权重）

| | |
|---|---|
| 权重格式 | `mxfp4` |
| 激活格式 | `mxfp8` |
| 方法 | `qat` |
| 粒度 | Group size 32, symmetric, 4-bit floating weights (compressed-tensors). |

**作用范围：** Routed expert weights; config exclusion list preserves other modules.

_说明：_ Card explicitly states MXFP4 weights / MXFP8 activations and QAT; do not label stored bfloat16 dtype as the complete weight format.

## 多模态

| | |
|---|---|
| 模态 | text, image |
| 融合方式 | `native_early` |

**融合方式说明：** MoonViT-V2 401M vision encoder; API inputs must preserve multimodal message structure.

### 视觉编码器

| | |
|---|---|
| 架构 | MoonViT-V2 |
| 层数 | 27 |
| 隐藏维度 | 1024 |
| 中间维度 | 4096 |
| 头数 | 12 |
| patch 大小 | 14 |
| 输入通道数 | [Unknown/Not Disclosed] |
| 输出维度 → LM | 7168 |
| 空间合并大小 | [Unknown/Not Disclosed] |
| 时序 patch 大小 | [Unknown/Not Disclosed] |

## 待解问题（open_questions）

- The explanation injected by encoding_k3.py still mentions medium, while its validation and the card accept only low/high/max.
- The full K3.1 pretraining/DSA-adaptation optimizer, token budget, learning-rate schedule, and RL algorithm are undisclosed; K3 history is not assumed to apply unchanged.
- No draft layer ships in text_config.num_nextn_predict_layers=0; the sources do not disclose a replacement speculative-decoding module.

---

_由 `data/extracted/kimi-k3.1-pro.json` 通过 `python -m llm_tech_matrix.extraction.render` 自动生成。请勿直接编辑此文件——修改 JSON 或渲染器。_
