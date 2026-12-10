# MiMo-V2.6-Flash-MOPD

> English: [mimo-v2.6-flash-mopd.md](./mimo-v2.6-flash-mopd.md)

*Schema 版本: 8*

_章节标题、字段名与样板文字译为中文；字段取值保留源材料原文（多为英文），以避免翻译引入偏差。术语解释见 [docs/glossary/](../../docs/glossary/)。_

## 概览

| | |
|---|---|
| 模型家族 | MiMo |
| 发布时间 | 2026-09 |
| 开放程度 | 开放权重 |
| 总参数量 | 309B (card; hub tensor accounting may differ) |
| 激活参数量 | 15B |

**变体策略（variant policy）：** MIT-licensed MOPD successor to MiMo-V2.6-Flash-RL. Pro/Flash and RL/MOPD are separate checkpoints, not runtime effort modes. The selected record is the Flash MOPD release; Pro dimensions and token budget must not be substituted. Dated official September 27 repetition-analysis blog announces the MOPD checkpoints; HF repository creation is not used as a launch-date proxy.

## 数据源

- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/resolve/a4e75e0c97f418be3bca40d6371c3a09638c0b94/config.json>
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/resolve/a4e75e0c97f418be3bca40d6371c3a09638c0b94/README.md>
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/resolve/a4e75e0c97f418be3bca40d6371c3a09638c0b94/chat_template.jinja>
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/resolve/a4e75e0c97f418be3bca40d6371c3a09638c0b94/configuration_mimo_v2.py>
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/resolve/a4e75e0c97f418be3bca40d6371c3a09638c0b94/modeling_mimo_v2.py>
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/resolve/a4e75e0c97f418be3bca40d6371c3a09638c0b94/dflash/config.json>
- <https://huggingface.co/api/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD>
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/resolve/9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92/MiMo_V2_6_technical_report.pdf>
- <https://mimo.xiaomi.com/blog/mimo-v2-6-tool-call-repetition>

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

RoPE scaling：

```json
{
  "partial_rotary_factor": 0.334,
  "rope_theta": 10000000.0,
  "rope_type": "default",
  "type": "default"
}
```

**混合注意力变体：**

| 名称 | 家族 | Q 头数 | KV 头数 | 头维度 | RoPE | 说明 |
|---|---|---|---|---|---|---|
| `sliding_window_attention` | `sliding_window` | 64 | 8 | 192 | SWA theta 10000. | 39 SWA layers, 128-token window; V head width 128; sink bias enabled. |
| `gqa` | `gqa` | 64 | 4 | 192 | Global theta 10000000; partial_rotary_factor=0.334. | 9 global layers; V head width 128. |

**层模式：** 48 layers: hybrid_layer_pattern 0=global (9), 1=SWA (39); first layer global and dense FFN.

**注意力补充说明：** Head_dim records Q/K width 192; V width is separately 128. SWA is content-blind and is not recorded as DSA/QSA sparse attention.

### FFN（hybrid）

**Dense 中间维度：** `16384`

**MoE：**

| | |
|---|---|
| 可路由专家数 | 256 |
| 每 token 激活专家数 | 8 |
| 共享专家数 | 0 |
| 单专家中间维度 | 2048 |

**路由：** Sigmoid noaux_tc top-k routing with normalized selected scores; no shared expert.

**层划分：** First layer dense, remaining 47 sparse MoE.

### 组件

| | |
|---|---|
| 激活函数 | SiLU/SwiGLU. |
| 归一化 | layernorm_epsilon=1e-6. |

**Embedding 说明：** Vocabulary 152576; untied embeddings.

### 辅助模块

**DFlash-style MTP drafter**

| | |
|---|---|
| 用途 | `speculative_decoding` |
| 是否随权重发布 | `True` |

**结构：** Separate dflash/ five-layer non-causal SWA draft, window 1024, block_size=8; predicts seven subsequent tokens for verification.

_说明：_ The shipped five-layer DFlash drafter and its block_size=8 are distinct from the historical MTP-3 rollout configuration inherited from SFT. Report section 6 describes default block-6 for RL rollouts; deployment draft block size is a separate setting.

### 并行 / 基础设施

[Unknown/Not Disclosed]

## 训练

| | |
|---|---|
| 优化器 | AdamW in pretraining; switch hidden matrices to Muown (Muon with row-norm control) in mid-training/RL, retaining AdamW for embeddings, LM head and router (report section 3.2). |
| 训练总 token 数 | 48T Flash pretraining: 26T text-only + 22T omni-modal (not Pro's 30T). |

**学习率调度：** [Unknown/Not Disclosed]

**数据配比说明：** Text corpus includes web, books, academic papers, code and STEM; vision covers captions/OCR/grounding/GUI/video; audio includes speech-text interleaving, ASR and captioning. Mid-training extends 256K to 1M; domain percentages undisclosed.

### 训练目标（next-token prediction 之外）

**Multi-Token Prediction (MTP)：**

| | |
|---|---|
| 深度（D） | [Unknown/Not Disclosed] |
| 损失权重调度 | [Unknown/Not Disclosed] |

_共享模块：_ Report section 2.1 explicitly uses SWA+dense-FFN MTP during pretraining. Section 6 describes MTP-3 inherited from SFT, then replaced by DFlash in RL rollouts.

### 对齐

**SFT：** Large-scale agentic demonstrations; SFT-prefix histories also enter MOPD2.

**RL 方法：** Mixed-task GRPO followed by MOPD2 multi-teacher on-policy distillation.

**RLAIF：** `[Unknown/Not Disclosed]`

**后训练阶段：**

| # | 名称 | 方法 | 描述 |
|---|---|---|---|
| 1 | Mixed-task RL | `rl` | Code/general/visual agents and cyber tasks; GRPO with multi-harness training and frozen router. |
| 2 | MOPD2 | `distillation` | Combine autonomous student rollouts, teacher-prefix single-turn rollouts and SFT-prefix single-turn rollouts. Specialized teachers also mitigate repeated tool calls. |

### 进阶

**自蒸馏：** [Unknown/Not Disclosed]

**混合精度：** [Unknown/Not Disclosed]

### 量化（发布权重）

| | |
|---|---|
| 权重格式 | `mxfp4` |
| 激活格式 | `FP8 E4M3 dynamic (config fmt=e4m3; no MXFP8 inference is made)` |
| 方法 | `qat` |
| 粒度 | mxfp4_block_size=32; weight_block_size=[128,128] also serialized for the FP8 path. |

**所处阶段：** MXFP4 QAT introduced in mid-training (report section 3.2).

_说明：_ Store dtype mxfp4 differs from the top-level bfloat16 dtype. Exact module scope remains undisclosed here.

**稳定性 trick：** Report section 5.4 freezes the MoE router during RL after diagnosing load collapse; MOPD checkpoint specifically targets tool-call repetition.

## 多模态

| | |
|---|---|
| 模态 | text, image, video, audio |
| 融合方式 | `other` |

**融合方式说明：** Text-only backbone pretraining followed by joint omni-modal training with in-house vision/audio encoders; media inputs feed the language decoder.

### 视觉编码器

| | |
|---|---|
| 架构 | MiMo ViT, 681M |
| 层数 | 28 |
| 隐藏维度 | 1280 |
| 中间维度 | 4608 |
| 头数 | 32 |
| patch 大小 | 16 |
| 输入通道数 | [Unknown/Not Disclosed] |
| 输出维度 → LM | 4096 |
| 空间合并大小 | 2 |
| 时序 patch 大小 | 2 |

### Vision token anchor（LM vocab ID）

| | |
|---|---|
| image_token_id | 151655 |
| video_token_id | 151656 |
| vision_start_token_id | 151652 |
| vision_end_token_id | 151653 |

**音频编码器：** 308M AudioTokenizer plus 127M, six-layer audio patch encoder.

_音频说明：_ Four 25-Hz code frames per patch become 6.25-Hz audio patches; input understanding does not assert audio waveform generation.

## 待解问题（open_questions）

- The full pretraining LR schedule and quantized-module exclusion scope remain undisclosed in this extraction.
- The historical MTP-3 rollout setting, pretraining MTP objective and shipped five-layer DFlash module describe different stages; objective prediction depth/loss are not inferred from a draft configuration.
- Card reports 309B total; exact combined tensor accounting is not reconciled here.

---

_由 `data/extracted/mimo-v2.6-flash-mopd.json` 通过 `python -m llm_tech_matrix.extraction.render` 自动生成。请勿直接编辑此文件——修改 JSON 或渲染器。_
