# NVIDIA Nemotron 3.5 Super VL 120B-A12B (BF16)

> English: [nemotron-3.5-super-vl-120b-a12b-bf16.md](./nemotron-3.5-super-vl-120b-a12b-bf16.md)

*Schema 版本: 8*

_章节标题、字段名与样板文字译为中文；字段取值保留源材料原文（多为英文），以避免翻译引入偏差。术语解释见 [docs/glossary/](../../docs/glossary/)。_

## 概览

| | |
|---|---|
| 模型家族 | Nemotron |
| 发布时间 | 2026-10 |
| 开放程度 | 开放权重 |
| 总参数量 | 120B (vendor rounded figure) |
| 激活参数量 | 12B |

**变体策略（variant policy）：** BF16 full-precision post-trained vision-language reference, released October 15 under OpenMDW-1.1. Base and NVFP4 siblings are separate artifacts. Super combines Mamba-2, attention and MoE; Gemma-derived Bolt is a different architecture, despite sharing the Nemotron 3.5 brand.

## 数据源

- <https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/resolve/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe/config.json>
- <https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/resolve/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe/README.md>
- <https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/resolve/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe/chat_template.jinja>
- <https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/resolve/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe/configuration_nemotron_h_omni.py>
- <https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/resolve/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe/modeling_nemotron_h_omni.py>
- <https://huggingface.co/api/models/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16>
- <https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf>

## 架构

### 骨干网络

| | |
|---|---|
| 层数 | [Unknown/Not Disclosed] |
| 隐藏维度 | 4096 |
| 上下文窗口 | 1048576 |

**上下文说明：** Config has 1,048,576 maximum positions. num_hidden_layers=88 counts heterogeneous blocks, not 88 attention-plus-FFN transformer layers.

### 注意力（hybrid）

| | |
|---|---|
| 变体 | hybrid |
| 头数 | 32 |
| KV 头数 | 2 |
| 头维度 | 128 |

**RoPE：** type=`[Unknown/Not Disclosed]`, base=`[Unknown/Not Disclosed]`

**混合注意力变体：**

| 名称 | 家族 | Q 头数 | KV 头数 | 头维度 | RoPE | 说明 |
|---|---|---|---|---|---|---|
| `mamba2` | `state_space` | 128 | [Unknown/Not Disclosed] | 64 | — | 40 Mamba-2 blocks; state size 128, 8 groups, convolution width 4, float32 recurrent cache. |
| `gqa` | `gqa` | 32 | 2 | 128 | — | 8 attention blocks in the 88-block stack. |

**层模式：** Config layers_block_type: 40 mamba + 40 moe + 8 attention blocks. Exact sequence retained in the source config.

**注意力补充说明：** No RoPE configuration is exposed; its absence alone is not used to assert a positional-encoding mechanism.

### FFN（moe）

**MoE：**

| | |
|---|---|
| 可路由专家数 | 512 |
| 每 token 激活专家数 | 22 |
| 共享专家数 | 1 |
| 单专家中间维度 | 2688 |
| 路由专家潜空间维度 | 1024 |

**路由：** Top-22 routed experts, probabilities normalized; routed_scaling_factor=5.0; shared expert intermediate width 5376.

**层划分：** 40 standalone latent-MoE blocks interleaved with 40 Mamba-2 and 8 attention blocks.

### 组件

| | |
|---|---|
| 激活函数 | ReLU-squared MoE FFN (mlp_hidden_act=relu2); SiLU Mamba path. |
| 归一化 | Config layer_norm_epsilon=1e-5. |

**Embedding 说明：** Vocabulary 131072, untied embeddings.

### 辅助模块

**Recursively shared MTP head**

| | |
|---|---|
| 用途 | `multi_token_prediction` |
| 是否随权重发布 | `True` |

**结构：** One next-token-prediction head with attention+MoE block pattern; recursively applied for multiple draft tokens.

_说明：_ Head is warmed up against a frozen backbone and boosted after post-training; module depth differs from recursive prediction count.

### 并行 / 基础设施

[Unknown/Not Disclosed]

## 训练

| | |
|---|---|
| 优化器 | SFT (report section 3.1): Adam, beta1=0.9, beta2=0.95, weight_decay=0.1. Optimizer for other stages: [Unknown/Not Disclosed]. |
| 训练总 token 数 | [Unknown/Not Disclosed] |

**学习率调度：** SFT (report section 3.1): warm up over 100 packed-sample-equivalents (approximately 9100 original records) to 1e-5, then constant. No single all-stage schedule is asserted.

**数据配比说明：** Initialized from Nemotron 3 Super Base. Card names 100B-token MTP warm-up, 1T distillation, 100B Indic continued pretraining, 35B context extension and 9B long-context recovery. SWE mid-training conflicts: 67B in card versus 65.4B in report. No aggregate inherited-base token budget is asserted.

### 训练目标（next-token prediction 之外）

**Multi-Token Prediction (MTP)：**

| | |
|---|---|
| 深度（D） | [Unknown/Not Disclosed] |
| 损失权重调度 | [Unknown/Not Disclosed] |

_共享模块：_ Recursively shared MTP head; rollout depth is configurable, not the head-layer count.

### 对齐

**SFT：** Two-stage joint language/vision SFT on reasoning, code, tools, chat, safety and long-context examples; packed sequences up to 524288.

**RL 方法：** RLVR and RLHF, followed by specialized-teacher training and multi-teacher on-policy distillation.

**RLAIF：** `[Unknown/Not Disclosed]`

**后训练阶段：**

| # | 名称 | 方法 | 描述 |
|---|---|---|---|
| 1 | Vision-language training | `continued_pretraining` | Attach C-RADIO encoder and connector to the language backbone. |
| 2 | Supervised fine-tuning | `sft` | Joint language/vision two-stage SFT. |
| 3 | RL and teacher consolidation | `rl+distillation` | RLVR/RLHF, specialized teachers and multi-teacher OPD. |
| 4 | MTP boosting | `distillation` | Further train shared MTP head against frozen post-trained backbone. |

**推理模式（runtime 可切换）：**

| 名称 | 触发方式 | 描述 |
|---|---|---|
| `regular` | enable_thinking=true, medium_effort=false (defaults) | Regular reasoning; runtime token budget is an independent control. |
| `medium-effort` | enable_thinking=true, medium_effort=true | Last user message receives the efficient reasoning suffix. |
| `reasoning-off` | enable_thinking=false | Template inserts an empty thinking block. |

- **`regular`**
    - Kwargs：`enable_thinking=true`, `medium_effort=false`
- **`medium-effort`**
    - Kwargs：`enable_thinking=true`, `medium_effort=true`
- **`reasoning-off`**
    - Kwargs：`enable_thinking=false`

**推理强度（reasoning effort）：**

| | |
|---|---|
| API 参数 | `medium_effort (chat-template kwarg; enable_thinking controls off)` |
| 注入方式 | `other` |
| 刻度 | `discrete` |

| 档位 | 数值 | 默认 | 注入内容 | 说明 |
|---|---|---|---|---|
| `regular` | — | ✓ | none | — |
| `medium-effort` | — |  | <br><br>{reasoning effort: efficient} | — |
| `reasoning-off` | — |  | <think></think> | — |

**生效条件：** Efficient suffix appended to the last user message when medium_effort is true. enable_thinking separately selects whether the generation prompt opens thinking.

**训练方法：** Report section 3.9: medium-effort SFT traces from Kimi K3 low effort, followed by RL with about 4% medium-effort prompts and length-adjusted rewards; truncated reasoning traces prepare runtime budget control.

_说明：_ Two Boolean template controls implement three trained modes; this is not a conventional reasoning_effort string parameter. Prefix-level delivery is other because the efficient tag is a user-message suffix.

**Tool-call 协议：**

| | |
|---|---|
| 格式 | `xml-like` |
| 起始 token | `<tool_call>` |
| 结束 token | `</tool_call>` |
| 参数编码方式 | Nested <function=NAME> and <parameter=NAME> blocks. |

### 进阶

**自蒸馏：** Distillation from Nemotron 3 Ultra Base plus post-training MOPD; teacher models are distinct, so this is not asserted to be same-model self-distillation.

**混合精度：** [Unknown/Not Disclosed]

## 多模态

| | |
|---|---|
| 模态 | text, image, video |
| 融合方式 | `projection_mlp` |

**融合方式说明：** C-RADIO encoder and connector extend an initially text-only language backbone. No audio encoder is configured (sound_config=null).

### 视觉编码器

| | |
|---|---|
| 架构 | C-RADIO ViT-Huge |
| 层数 | 32 |
| 隐藏维度 | 1280 |
| 中间维度 | [Unknown/Not Disclosed] |
| 头数 | 16 |
| patch 大小 | 16 |
| 输入通道数 | 3 |
| 输出维度 → LM | [Unknown/Not Disclosed] |
| 空间合并大小 | [Unknown/Not Disclosed] |
| 时序 patch 大小 | [Unknown/Not Disclosed] |

### Vision token anchor（LM vocab ID）

| | |
|---|---|
| image_token_id | 18 |
| video_token_id | [Unknown/Not Disclosed] |
| vision_start_token_id | [Unknown/Not Disclosed] |
| vision_end_token_id | [Unknown/Not Disclosed] |

## 待解问题（open_questions）

- Card reports 67B SWE mid-training tokens, report states 65.4B; both source statements are retained.
- The collected sources do not establish the aggregate pretraining token budget or a single optimizer/LR schedule covering all stages.
- The 88-block count is not comparable to a standard transformer layer count without its 40/40/8 decomposition.
- No FP4-QAT adoption is attributed to this BF16 record based only on its separate NVFP4 sibling.

---

_由 `data/extracted/nemotron-3.5-super-vl-120b-a12b-bf16.json` 通过 `python -m llm_tech_matrix.extraction.render` 自动生成。请勿直接编辑此文件——修改 JSON 或渲染器。_
