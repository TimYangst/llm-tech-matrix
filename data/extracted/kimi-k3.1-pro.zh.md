# Kimi-K3.1-Pro

> English: [kimi-k3.1-pro.md](./kimi-k3.1-pro.md)

*Schema 版本: 10*

_章节标题、字段名与样板文字译为中文；字段取值保留源材料原文（多为英文），以避免翻译引入偏差。术语解释见 [docs/glossary/](../../docs/glossary/)。_

## 概览

| | |
|---|---|
| 模型家族 | Kimi |
| 发布时间 | 2026-11 |
| 开放程度 | 开放权重 |
| 总参数量 | 2.8T |
| 激活参数量 | 104B |

**变体策略（variant policy）：** Public weights inspected at c51ef0766d2cef8b78c972f97710245f9866c939; repository-creation month is used when no release date is stated in the model card. Open release under custom Kimi-K3.1-Pro License. Hosted Highspeed is announced separately with 2–3× speed; no separate Highspeed checkpoint is claimed.

## 数据源

- <https://huggingface.co/moonshotai/Kimi-K3.1-Pro/raw/c51ef0766d2cef8b78c972f97710245f9866c939/README.md>
- <https://huggingface.co/moonshotai/Kimi-K3.1-Pro/raw/c51ef0766d2cef8b78c972f97710245f9866c939/config.json>
- <https://huggingface.co/moonshotai/Kimi-K3.1-Pro/raw/c51ef0766d2cef8b78c972f97710245f9866c939/tokenizer_config.json>
- <https://huggingface.co/moonshotai/Kimi-K3.1-Pro/raw/c51ef0766d2cef8b78c972f97710245f9866c939/generation_config.json>
- <https://huggingface.co/moonshotai/Kimi-K3.1-Pro/raw/c51ef0766d2cef8b78c972f97710245f9866c939/LICENSE>
- <https://www.kimi.ai/blog/kimi-k3-1-pro>
- <https://huggingface.co/api/models/moonshotai/Kimi-K3.1-Pro>
- <https://docs.sglang.io/cookbook/autoregressive/Moonshotai/Kimi-K3.1-Pro.md>
- <https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro.md>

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
| `kda` | `linear_attention` | 96 | 96 | 128 | — | 69 layers; 1-based IDs in linear_attn_config; gate_lower_bound=-5.0. |
| `gated_mla` | `mla` | 96 | [Unknown/Not Disclosed] | [Unknown/Not Disclosed] | NoPE | 24 Gated DSA layers replace K3 Gated MLA; latent KV compression retained. |

**层模式：** 69 KDA + 24 Gated DSA; 1-based Full/DSA IDs: [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 93]

**稀疏注意力：**

| | |
|---|---|
| 类型 | `dsa` |
| 保留条目数（top-k） | 2048 |
| Indexer 头数 | 32 |
| Indexer 头维度 | 128 |

**选择规则：** Top-2048 keys per query; dsa_config indexer has no RoPE.

_说明：_ Gated DSA replaces the full-attention Gated MLA layers of Kimi K3; this is an attention change as well as a post-training update.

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

**路由：** Config: topk_method=noaux_tc, topk_group=1, routed_scaling_factor=1.0, moe_router_activation_func=sigmoid

**层划分：** First 1 dense layers, remaining layers MoE.

### 组件

| | |
|---|---|
| 激活函数 | SiTU-GLU (card); activation_situ_beta=4, activation_situ_linear_beta=25. |
| 归一化 | RMSNorm (`rms_norm_eps=1e-05`) |

**Embedding 说明：** vocab_size=163840; tie_word_embeddings=False.

### 残差连接

| | |
|---|---|
| 类型 | `attnres` |
| 扩展因子（n_hc） | 1 |
| 求解迭代数 | [Unknown/Not Disclosed] |
| 动态参数化 | `[Unknown/Not Disclosed]` |

**约束：** [Unknown/Not Disclosed]

_说明：_ attn_res_block_size=12; do not infer the complete operator from this config.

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

**RL 方法：** Large-scale joint RL across hundreds of downstream domains; exact objective undisclosed.

**RLAIF：** `[Unknown/Not Disclosed]`

**后训练阶段：**

| # | 名称 | 方法 | 描述 |
|---|---|---|---|
| 1 | K3.1 Pro joint RL | `Joint reinforcement learning` | Post-trained from Kimi K3 with substantially more post-training compute. Open-release cyber-related data was removed from both mid-training and RL mixes (official blog). |

**推理模式（runtime 可切换）：**

| 名称 | 触发方式 | 描述 |
|---|---|---|
| `reasoning_effort=low` | Set top-level reasoning_effort=low | Card-supported effort level. |
| `reasoning_effort=high` | Set top-level reasoning_effort=high | Card-supported effort level. |
| `reasoning_effort=max` | Default. | Card-supported effort level. |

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
| `low` | — |  | Top-level reasoning_effort request field | — |
| `high` | — |  | Top-level reasoning_effort request field | — |
| `max` | — | ✓ | Top-level reasoning_effort request field | — |

**生效条件：** Model Usage in the pinned card; exact token rendering not disclosed.

### 进阶

**自蒸馏：** [Unknown/Not Disclosed]

**混合精度：** [Unknown/Not Disclosed]

### 量化（发布权重）

| | |
|---|---|
| 权重格式 | `mxfp4` |
| 激活格式 | `mxfp8` |
| 方法 | `qat` |
| 粒度 | group_size=32, symmetric floating weights |

**作用范围：** Routed expert weights; config excludes attention, shared experts, router, LM head, vision and projector.

## 多模态

| | |
|---|---|
| 模态 | text, image |
| 融合方式 | `native_early` |

**融合方式说明：** Native image/text model (card); 401M vision encoder; patchmergerv2 projector (config).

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

_说明：_ Config: merge_type=sd2_tpool, merge_kernel_size=[2, 2], mm_projector_type=patchmergerv2

### Vision token anchor（LM vocab ID）

| | |
|---|---|
| image_token_id | [Unknown/Not Disclosed] |
| video_token_id | [Unknown/Not Disclosed] |
| vision_start_token_id | [Unknown/Not Disclosed] |
| vision_end_token_id | [Unknown/Not Disclosed] |

## 推测解码：官方指导

| | |
|---|---|
| 评估状态 | documented |
| 模型是否默认开启 | [Unknown/Not Disclosed] |

Native draft design, framework algorithm name, physical module count, drafted-token count and recipe default are separate fields. No model-wide default-on behavior is inferred; hardware/workload-specific recipes can enable or disable speculation.

### dflash

| | |
|---|---|
| 草稿权重来源 | separate_checkpoint |
| 草稿模型 | RadixArk/Kimi-K3.1-Dflash2-Preview |
| 配方 ID | dflash2-sglang |

- [Spec Decode](https://docs.sglang.io/cookbook/autoregressive/Moonshotai/Kimi-K3.1-Pro.md): DFLASH with the Kimi-K3.1-Dflash2-Preview draft.

### dspark

| | |
|---|---|
| 草稿权重来源 | separate_checkpoint |
| 草稿模型 | Inferact/Kimi-K3.1-Pro-DSpark |
| 配方 ID | dspark-vllm-ascend |

- [Kimi K3.1 Pro on Ascend](https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro.md): Use the DSpark sliding-window draft on both platforms.

**dflash2-sglang:** SGLang external DFlash2

| | |
|---|---|
| 引擎算法 | DFLASH |
| 草稿 token 数 | 8 |
| token 计数参数 | [Unknown/Not Disclosed] |
| 配方默认开启 | [Unknown/Not Disclosed] |
| 引擎 | sglang |
| 适用条件 | NVIDIA recipe; explicit request-cap setting required |

| | |
|---|---|
| --speculative-algorithm | DFLASH |
| --speculative-draft-model-path | RadixArk/Kimi-K3.1-Dflash2-Preview |
| --enable-linear-replayssm-spec | true |

**dspark-vllm-ascend:** vLLM-Ascend external DSpark

| | |
|---|---|
| 引擎算法 | dspark |
| 草稿 token 数 | [Unknown/Not Disclosed] |
| token 计数参数 | [Unknown/Not Disclosed] |
| 配方默认开启 | [Unknown/Not Disclosed] |
| 引擎 | vllm-ascend |
| 适用条件 | Ascend A3 W4A8 or 950DT W4A8 MXFP; platform-specific v0.34.0 image |

| | |
|---|---|
| --speculative-config | {"method": "dspark", "model": "Inferact/Kimi-K3.1-Pro-DSpark"} |

## 推理执行规则

评估状态：documented

Only source-documented inference guidance is asserted.

### SGLang external DFlash2 (`dflash2-sglang`)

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
| --speculative-draft-model-path | RadixArk/Kimi-K3.1-Dflash2-Preview |
| --enable-linear-replayssm-spec | true |

Conditions: NVIDIA recipe; explicit request-cap setting required

Block 8 in the stated recipe, block 6 for high-throughput DCP8 decode; other AMD/TPU recipes differ. Use the same draft-ring setting on both PD roles.

**证据:**

- [Spec Decode](https://docs.sglang.io/cookbook/autoregressive/Moonshotai/Kimi-K3.1-Pro.md): DFLASH with the Kimi-K3.1-Dflash2-Preview draft.

### vLLM-Ascend external DSpark (`dspark-vllm-ascend`)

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

Engine: vllm-ascend; hardware: [Unknown/Not Disclosed]

| | |
|---|---|
| --speculative-config | {"method": "dspark", "model": "Inferact/Kimi-K3.1-Pro-DSpark"} |

Conditions: Ascend A3 W4A8 or 950DT W4A8 MXFP; platform-specific v0.34.0 image

Resolve target and external draft through ModelScope or identical local mounts. The source also scopes off TPU speculative support; no default-on model claim is made.

**证据:**

- [Kimi K3.1 Pro on Ascend](https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro.md): Use the DSpark sliding-window draft on both platforms.

## 待解问题（open_questions）

- The release-specific pretraining token count, learning-rate schedule and full post-training recipe are not disclosed in the registered sources.
- K3.1 uses 1-based attention layer IDs; canonical notes preserve that convention rather than treating them as zero-based.

---

_由 `data/extracted/kimi-k3.1-pro.json` 通过 `python -m llm_tech_matrix.extraction.render` 自动生成。请勿直接编辑此文件——修改 JSON 或渲染器。_
