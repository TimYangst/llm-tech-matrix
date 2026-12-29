# MiMo-V2.6-Flash-MOPD

> English: [mimo-v2.6-flash-mopd.md](./mimo-v2.6-flash-mopd.md)

*Schema 版本: 10*

_章节标题、字段名与样板文字译为中文；字段取值保留源材料原文（多为英文），以避免翻译引入偏差。术语解释见 [docs/glossary/](../../docs/glossary/)。_

## 概览

| | |
|---|---|
| 模型家族 | MiMo |
| 发布时间 | 2026-09 |
| 开放程度 | 开放权重 |
| 总参数量 | 309B |
| 激活参数量 | 15B |

**变体策略（variant policy）：** Public weights inspected at a4e75e0c97f418be3bca40d6371c3a09638c0b94; repository-creation month is used when no release date is stated in the model card. MIT card. MOPD upgrade of Flash-RL, with Pro/RL/Distill siblings separate. Text/image/video/audio understanding; no audio-generation capability claimed.

## 数据源

- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/raw/a4e75e0c97f418be3bca40d6371c3a09638c0b94/README.md>
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/raw/a4e75e0c97f418be3bca40d6371c3a09638c0b94/config.json>
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/raw/a4e75e0c97f418be3bca40d6371c3a09638c0b94/chat_template.jinja>
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/raw/a4e75e0c97f418be3bca40d6371c3a09638c0b94/tokenizer_config.json>
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/raw/a4e75e0c97f418be3bca40d6371c3a09638c0b94/generation_config.json>
- <https://huggingface.co/api/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD>

## 架构

### 骨干网络

| | |
|---|---|
| 层数 | 48 |
| 隐藏维度 | 4096 |
| 上下文窗口 | 1048576 |

### 注意力（hybrid）

| | |
|---|---|
| 变体 | hybrid |
| 头数 | 64 |
| KV 头数 | 4 |
| 头维度 | 192 |

**RoPE：** type=`standard`, base=`10000000`

**混合注意力变体：**

| 名称 | 家族 | Q 头数 | KV 头数 | 头维度 | RoPE | 说明 |
|---|---|---|---|---|---|---|
| `sliding_window_attention` | `sliding_window` | 64 | 8 | 192 | — | 39 SWA layers; V head dim128; window128; learned attention sink bias. |
| `gqa` | `gqa` | 64 | 4 | 192 | — | 9 global layers; V head dim128. |

**层模式：** Global attention at config hybrid_layer_pattern=0; SWA at 1. Raw zero-indexed global layers: [0, 5, 11, 17, 23, 29, 35, 41, 47]

### FFN（hybrid）

**Dense 中间维度：** `16384`

**MoE：**

| | |
|---|---|
| 可路由专家数 | 256 |
| 每 token 激活专家数 | 8 |
| 共享专家数 | 0 |
| 单专家中间维度 | 2048 |

**路由：** Config: scoring_func=sigmoid, topk_method=noaux_tc, topk_group=1, n_group=1, norm_topk_prob=True, moe_router_dtype=bfloat16

**层划分：** Layer0 dense FFN; remaining47 MoE; no shared experts (card).

### 组件

| | |
|---|---|
| 激活函数 | silu |
| 归一化 | [Unknown/Not Disclosed] |

**Embedding 说明：** vocab_size=152576; tie_word_embeddings=False.

### 辅助模块

**DFlash-style speculative decoder**

| | |
|---|---|
| 用途 | `speculative_decoding` |
| 是否随权重发布 | `True` |

**结构：** Card:5 SWA layers, window1024, predicting7 subsequent tokens per forward pass.

_说明：_ Config num_nextn_predict_layers=3 differs from card 5-layer drafter; kept as a source disagreement rather than conflated with MTP horizon.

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

**RL 方法：** MOPD2 after the Flash-RL checkpoint; exact Flash-RL objective not restated in this card.

**RLAIF：** `[Unknown/Not Disclosed]`

**后训练阶段：**

| # | 名称 | 方法 | 描述 |
|---|---|---|---|
| 1 | MOPD2 capability integration | `Multi-teacher on-policy distillation` | Three update streams: standard MOPD full rollouts, teacher-prefix OPD one-turn continuations, and SFT-prefix OPD. mixRL teachers cover verifiable domains; SFT teachers cover open domains without reliable rewards. |
| 2 | Tool-call repetition mitigation | `Specialized-teacher OPD` | Short teacher run folded into the normal MOPD pass to reduce repeated or near-identical tool calls. |

### 进阶

**自蒸馏：** [Unknown/Not Disclosed]

**混合精度：** [Unknown/Not Disclosed]

### 量化（发布权重）

| | |
|---|---|
| 权重格式 | `fp4+fp8 mixed` |
| 激活格式 | `dynamic FP8 e4m3` |
| 方法 | `[Unknown/Not Disclosed]` |
| 粒度 | FP8 128×128 weight blocks; MXFP4 block32 |

**作用范围：** Config quant_method=fp8 with store_dtype=mxfp4; attention o_proj entries ignored.

_说明：_ The release config records mixed storage precision; the card does not state whether this checkpoint’s quantization is QAT or PTQ.

## 多模态

| | |
|---|---|
| 模态 | text, image, video, audio |
| 融合方式 | `native_early` |

**融合方式说明：** Vision encoder and language backbone are shipped together in the conditional-generation checkpoint; projector shape comes from the config.

### 视觉编码器

| | |
|---|---|
| 架构 | MiMo ViT;681M parameters;28 layers(24 SWA+4 global). |
| 层数 | 28 |
| 隐藏维度 | 1280 |
| 中间维度 | 4608 |
| 头数 | 32 |
| patch 大小 | 16 |
| 输入通道数 | 3 |
| 输出维度 → LM | 4096 |
| 空间合并大小 | 2 |
| 时序 patch 大小 | 2 |

_说明：_ Config:

### Vision token anchor（LM vocab ID）

| | |
|---|---|
| image_token_id | 151655 |
| video_token_id | 151656 |
| vision_start_token_id | 151652 |
| vision_end_token_id | 151653 |

**音频编码器：** 308M AudioTokenizer:24 layers(12 SWA+12 global), hidden1024,20 RVQ codebooks;127M audio patch encoder:6 layers,4 frames per patch(25Hz→6.25Hz).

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
| 配方 ID | mtp-sglang |

DFlash-style architecture description; not a claim that the native drafter is DSpark.

- [Speculative Decoder](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/raw/a4e75e0c97f418be3bca40d6371c3a09638c0b94/README.md): 5-layer SWA MTP drafter (DFlash-style). Predicts 7 subsequent tokens per forward pass for parallel verification.

**mtp-sglang:** SGLang EAGLE interface for the released drafter

| | |
|---|---|
| 引擎算法 | EAGLE |
| 草稿 token 数 | 4 |
| token 计数参数 | --speculative-num-draft-tokens |
| 配方默认开启 | [Unknown/Not Disclosed] |
| 引擎 | sglang |
| 适用条件 | — |

| | |
|---|---|
| --speculative-algorithm | EAGLE |
| --speculative-num-steps | 3 |
| --speculative-eagle-topk | 1 |
| --speculative-num-draft-tokens | 4 |

## 推理执行规则

评估状态：documented

Only source-documented inference guidance is asserted.

### SGLang EAGLE interface for the released drafter (`mtp-sglang`)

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
| --speculative-algorithm | EAGLE |
| --speculative-num-steps | 3 |
| --speculative-eagle-topk | 1 |
| --speculative-num-draft-tokens | 4 |

Card describes a DFlash-style five-layer MTP drafter but the launch example uses EAGLE 3/1/4. Architecture horizon, physical layer count and engine draft settings must not be conflated.

**证据:**

- [Speculative Decoder](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/raw/a4e75e0c97f418be3bca40d6371c3a09638c0b94/README.md): 5-layer SWA MTP drafter (DFlash-style). Predicts 7 subsequent tokens per forward pass for parallel verification.
- [SGLang deployment](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/raw/a4e75e0c97f418be3bca40d6371c3a09638c0b94/README.md): --speculative-num-steps 3

## 待解问题（open_questions）

- The release-specific pretraining token count, learning-rate schedule and full post-training recipe are not disclosed in the registered sources.
- The card describes a 5-layer drafter predicting7 tokens, while config num_nextn_predict_layers=3. Layer count and prediction horizon are distinct; implementation/weight index is needed to reconcile them.

---

_由 `data/extracted/mimo-v2.6-flash-mopd.json` 通过 `python -m llm_tech_matrix.extraction.render` 自动生成。请勿直接编辑此文件——修改 JSON 或渲染器。_
