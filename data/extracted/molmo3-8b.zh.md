# Molmo3-8B

> English: [molmo3-8b.md](./molmo3-8b.md)

*Schema 版本: 8*

_章节标题、字段名与样板文字译为中文；字段取值保留源材料原文（多为英文），以避免翻译引入偏差。术语解释见 [docs/glossary/](../../docs/glossary/)。_

## 概览

| | |
|---|---|
| 模型家族 | Molmo |
| 发布时间 | 2026-12 |
| 开放程度 | 开放权重 |
| 总参数量 | 8B-class language backbone; exact combined model total undisclosed |
| 激活参数量 | [Unknown/Not Disclosed] |

**变体策略（variant policy）：** Apache-2.0 8B checkpoint, separate from Molmo3-4B. Initialized from Qwen3-8B and SigLIP 2 so400m; these pretrained components do not make this a Qwen thinking/agentic checkpoint. Card notes academic/non-commercial third-party training datasets and asks users to review data terms.

## 数据源

- <https://huggingface.co/allenai/Molmo3-8B/resolve/b00d957bc9516a4483c7ee83d63718c25a53c108/config.json>
- <https://huggingface.co/allenai/Molmo3-8B/resolve/b00d957bc9516a4483c7ee83d63718c25a53c108/README.md>
- <https://huggingface.co/allenai/Molmo3-8B/resolve/b00d957bc9516a4483c7ee83d63718c25a53c108/chat_template.jinja>
- <https://huggingface.co/allenai/Molmo3-8B/resolve/b00d957bc9516a4483c7ee83d63718c25a53c108/configuration_molmo3.py>
- <https://huggingface.co/allenai/Molmo3-8B/resolve/b00d957bc9516a4483c7ee83d63718c25a53c108/modeling_molmo3.py>
- <https://huggingface.co/api/models/allenai/Molmo3-8B>
- <https://allenai.org/blog/molmo3>

## 架构

### 骨干网络

| | |
|---|---|
| 层数 | 36 |
| 隐藏维度 | 4096 |
| 上下文窗口 | 16384 |

### 注意力（gqa）

| | |
|---|---|
| 变体 | gqa |
| 头数 | 32 |
| KV 头数 | 8 |
| 头维度 | 128 |

**RoPE：** type=`standard`, base=`1000000`

**注意力补充说明：** Qwen3-style QK norm. Same-image/frame vision tokens attend bidirectionally; the decoder is otherwise causal. This is not a switchable reasoning-effort model.

### FFN（dense）

**Dense 中间维度：** `12288`

### 组件

| | |
|---|---|
| 激活函数 | SiLU language MLP; GELU vision MLP. |
| 归一化 | Language RMSNorm epsilon 1e-6, QK norm type qwen3; vision layer_norm_eps=1e-6. |

**Embedding 说明：** 151936 original input-embedding rows frozen during training; 128 added rows trained, total vocabulary 152064; untied embeddings.

### 辅助模块

**Pointing and segmentation heads**

| | |
|---|---|
| 用途 | `other` |
| 是否随权重发布 | `True` |

**结构：** Attention-based coarse-to-fine patch/subpatch/location pointing, plus a native mask head with two-step learned diffusion refinement.

_说明：_ Grounding outputs accompany token output; these are dedicated heads, not image generation by the language decoder.

### 并行 / 基础设施

[Unknown/Not Disclosed]

## 训练

| | |
|---|---|
| 优化器 | [Unknown/Not Disclosed] |
| 训练总 token 数 | [Unknown/Not Disclosed] |

**学习率调度：** [Unknown/Not Disclosed]

**数据配比说明：** Two-stage training: image-only then image/multi-image/video, using public data, PixMo/Molmo2/MolmoPoint/WildDet3D and 11 newly constructed datasets. The card says new datasets will be released; do not claim all data is already downloadable.

### 训练目标（next-token prediction 之外）

**其他训练目标：**

- Next-token prediction with cross-entropy pointing supervision and focal/Dice mask losses (weights 20 and 5).

### 对齐

**SFT：** Supervised multimodal/grounding training of pretrained language and vision components; all parameters trainable except original input-vocabulary rows.

**RL 方法：** [Unknown/Not Disclosed]

**RLAIF：** `[Unknown/Not Disclosed]`

### 进阶

**自蒸馏：** [Unknown/Not Disclosed]

**混合精度：** [Unknown/Not Disclosed]

## 多模态

| | |
|---|---|
| 模态 | text, image, video |
| 融合方式 | `projection_mlp` |

**融合方式说明：** Attention pooling of 2x2 image / 3x3 video patch windows, then MLP projection into the LM; optional depth-map features are added.

### 视觉编码器

| | |
|---|---|
| 架构 | SigLIP 2 so400m initialized ViT |
| 层数 | 25 |
| 隐藏维度 | 1152 |
| 中间维度 | 4304 |
| 头数 | 16 |
| patch 大小 | 14 |
| 输入通道数 | 3 |
| 输出维度 → LM | [Unknown/Not Disclosed] |
| 空间合并大小 | [Unknown/Not Disclosed] |
| 时序 patch 大小 | [Unknown/Not Disclosed] |

### Vision token anchor（LM vocab ID）

| | |
|---|---|
| image_token_id | [Unknown/Not Disclosed] |
| video_token_id | [Unknown/Not Disclosed] |
| vision_start_token_id | 151936 |
| vision_end_token_id | 151937 |

## 待解问题（open_questions）

- Exact combined parameter count is not disclosed; 8B denotes the language-backbone class and must not be treated as all module parameters.
- Weights are FP32 (card and config) while examples request BF16 compute; training precision is not inferred from either.
- Config adapter vision_feature_layer=[24,18] differs from the card prose describing third-/ninth-to-last ViT layers; preserve the discrepancy for implementation review.
- Optimizer, token budget and LR schedule remain unknown; the card says long-context training was skipped.

---

_由 `data/extracted/molmo3-8b.json` 通过 `python -m llm_tech_matrix.extraction.render` 自动生成。请勿直接编辑此文件——修改 JSON 或渲染器。_
