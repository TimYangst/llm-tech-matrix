# Mistral Large 4 (1T-A52B)

> English: [mistral-large-4-1t-a52b.md](./mistral-large-4-1t-a52b.md)

*Schema 版本: 8*

_章节标题、字段名与样板文字译为中文；字段取值保留源材料原文（多为英文），以避免翻译引入偏差。术语解释见 [docs/glossary/](../../docs/glossary/)。_

## 概览

| | |
|---|---|
| 模型家族 | Mistral |
| 发布时间 | 2026-10 |
| 开放程度 | 开放权重 |
| 总参数量 | Approximately 1T (model card; product documentation also reports 1.05T) |
| 激活参数量 | 49B per token; 52B including embeddings/output layers |

**变体策略（variant policy）：** Released October 29 under the Mistral Ecosystem Open-Weight License; the October 6 API preview is distinct. This record describes the FP8 reference checkpoint. NVFP4 is a separate calibrated deployment sibling, not QAT evidence. The 49B/52B distinction is explicitly explained in the card.

## 数据源

- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/config.json>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/README.md>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/LICENSE>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/chat_template.jinja>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/params.json>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/assets/technical_report.pdf>
- <https://huggingface.co/api/models/mistralai/Mistral-Large-4-1T-A52B>
- <https://legal.mistral.ai/ai-governance/models/mistral-large-4/>
- <https://docs.mistral.ai/models/mistral-large>

## 架构

### 骨干网络

| | |
|---|---|
| 层数 | 72 |
| 隐藏维度 | 6144 |
| 上下文窗口 | 1048576 |

### 注意力（mla）

| | |
|---|---|
| 变体 | mla |
| 头数 | 64 |
| KV 头数 | [Unknown/Not Disclosed] |
| 头维度 | [Unknown/Not Disclosed] |

**RoPE：** type=`yarn`, base=`10000`

RoPE scaling：

```json
{
  "attention_factor": 1.0,
  "beta_fast": 32,
  "beta_slow": 1,
  "factor": 2048,
  "original_max_position_embeddings": 512,
  "rope_theta": 10000.0,
  "rope_type": "yarn"
}
```

**MLA 特有字段：**

| | |
|---|---|
| kv_lora_rank | 512 |
| q_lora_rank | [Unknown/Not Disclosed] |
| qk_nope_head_dim | 64 |
| qk_rope_head_dim | 64 |
| v_head_dim | 128 |

**层模式：** All 72 layers use indexed attention. The native params.json explicitly specifies rope,rope,rope,nope per four-layer group: 54 rotary and 18 NoPE layers. The HF field no_rope_layers uses ones at the rotary positions, so its name is not interpreted as a Boolean NoPE mask.

**注意力补充说明：** Report sections 3.2.1-3.2.2 describe learned rotary frequencies (LeRoPE), SSMax, and retained YOCO sharing in the final model. YaRN config factor=2048 and original_max_position_embeddings=512 are serialized rotary settings; 512 is not a claim about pretraining sequence length.

**稀疏注意力：**

| | |
|---|---|
| 类型 | `dsa` |
| 保留条目数（top-k） | 2048 |
| Indexer 头数 | 32 |
| Indexer 头维度 | 128 |

**选择规则：** Top-2048 key tokens via a lightweight indexer.

**训练配方：** Report section 3.2.3: about 15.1B-token frozen-backbone indexer warm-up, then 198B-token joint sparse training.

_说明：_ 44 full indexers and 28 shared indexers in config; sharing reduces redundant indexer work.

**跨层共享：**

| 类型 | 共享内容 | 来源层 | 复用层 |
|---|---|---|---|
| `yoco` | `kv` | [35] | [39, 43, 47, 51, 55, 59, 63, 67, 71] |
| `indexshare` | `other` | [Unknown/Not Disclosed] | [17, 18, 21, 22, 25, 26, 29, 30, 33, 34, 37, 38, 41, 42, 45, 46, 49, 50, 53, 54, 57, 58, 61, 62, 65, 66, 69, 70] |

- **`yoco`** (kv)
    - _说明：_ Exact config kv_source_layers mapping: {"35": [39, 43, 47, 51, 55, 59, 63, 67, 71]}. Retained YOCO among original second-half global layers; the report explicitly says CLA and SWA were removed.
- **`indexshare`** (other)
    - _说明：_ Shared DSA indexer across former SWA members of original hybrid groups starting at L16 (report section 3.2.3). The sources do not separately specify indexer producer IDs or whether every intermediate/top-k tensor is reused.

### FFN（hybrid）

**Dense 中间维度：** `24576`

**MoE：**

| | |
|---|---|
| 可路由专家数 | 128 |
| 每 token 激活专家数 | 4 |
| 共享专家数 | 1 |
| 单专家中间维度 | 6144 |

**路由：** Granularity 4; load-balancing auxiliary loss aggregated over expert-parallel groups, not a claim of auxiliary-loss-free routing.

**层划分：** Layer 0 dense; layers 1-71 sparse MoE (config.mlp_layer_types).

### 组件

| | |
|---|---|
| 激活函数 | SiLU/SwiGLU. |
| 归一化 | RMSNorm epsilon 1e-5; final logit softcap 30. |

**Embedding 说明：** Vocabulary 204800, untied embeddings.

### 辅助模块

**Embedded DSpark draft head**

| | |
|---|---|
| 用途 | `speculative_decoding` |
| 是否随权重发布 | `True` |

**结构：** Three dense MLA draft layers in BF16; three-token draft block, recurrent rank-512 Markov head, target activation layers [1,18,36,54,71] in params.json.

**启用方式：** vLLM --speculative-config with method=dspark and num_speculative_tokens=3.

_说明：_ Shipped draft architecture is not evidence of a multi-token-prediction training objective; the objective remains undisclosed.

### 并行 / 基础设施

Report: PyTorch/CUDA pretraining on 3840 GB200 GPUs, expert parallelism, ZeRO-2, activation recomputation/offload and communication overlap. These are vendor-reported training conditions.

## 训练

| | |
|---|---|
| 优化器 | AdamW, beta1=beta2=0.975 (pretraining). |
| 训练总 token 数 | [Unknown/Not Disclosed] |

**学习率调度：** Scaling-law predictor sets peak LR from width, depth, training horizon, expert expansion and batch size; LR rescaled per batch-size stage. Exact peak LR and full decay schedule undisclosed.

**数据配比说明：** Report phase 1 (65% of curriculum): web/docs/code/misc 56.3/18.7/16.9/8.1%; phase 2 (35%): 32/19/39/10%. Interleaved text-image pretraining; sequence length 4K to 40K. Vision encoder separately pretrained for 8T tokens; this is not the LM total token budget.

### 对齐

**SFT：** Vision encoder unfrozen for SFT; agent-authored tasks and executable verifiers support post-training.

**RL 方法：** Large-scale asynchronous RL; precise algorithm is not named in this extraction.

**RLAIF：** `[Unknown/Not Disclosed]`

**后训练阶段：**

| # | 名称 | 方法 | 描述 |
|---|---|---|---|
| 1 | Supervised fine-tuning | `sft` | Instruction, multimodal and agent tasks; unfreeze vision encoder. |
| 2 | Reinforcement learning | `rl` | Agent-authored executable environments for coding, cyber and knowledge work, with verification and reward-hacking checks. |
| 3 | Reasoning-effort consolidation | `distillation` | Multiple teachers with different verbosity levels consolidated into high/medium/low effort modes. |

**推理模式（runtime 可切换）：**

| 名称 | 触发方式 | 描述 |
|---|---|---|
| `low` | reasoning_effort=low | Published low inference setting. |
| `medium` | reasoning_effort=medium | Published medium inference setting. |
| `high` | reasoning_effort=high (default) | Published high inference setting. |

- **`low`**
    - Kwargs：`reasoning_effort=low`
    - 推荐采样参数：`temperature=1.0`, `top_p=0.95`
- **`medium`**
    - Kwargs：`reasoning_effort=medium`
    - 推荐采样参数：`temperature=1.0`, `top_p=0.95`
- **`high`**
    - Kwargs：`reasoning_effort=high`
    - 推荐采样参数：`temperature=1.0`, `top_p=0.95`

**推理强度（reasoning effort）：**

| | |
|---|---|
| API 参数 | `reasoning_effort` |
| 注入方式 | `control_token` |
| 刻度 | `discrete` |

| 档位 | 数值 | 默认 | 注入内容 | 说明 |
|---|---|---|---|---|
| `low` | — |  | [MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS] | — |
| `medium` | — |  | [MODEL_SETTINGS]{"reasoning_effort": "medium"}[/MODEL_SETTINGS] | — |
| `high` | — | ✓ | [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS] | — |

**非法取值的处理：** Template raises for values outside low/medium/high.

**训练方法：** Multi-teacher distillation from checkpoints with different verbosity.

_说明：_ Template uses a model-settings control block; it can also contain JSON output schema settings.

### 进阶

**自蒸馏：** [Unknown/Not Disclosed]

**混合精度：** FP8 tensor-core pretraining; report section 2.3. Top-level dtype bfloat16 coexists with stored FP8 weights.

### 量化（发布权重）

| | |
|---|---|
| 权重格式 | `FP8 (e4m3)` |
| 激活格式 | `Dynamic FP8; exponent/mantissa format not separately disclosed for activations.` |
| 方法 | `[Unknown/Not Disclosed]` |
| 粒度 | 128x128 weight blocks. |

**作用范围：** Reference release; quant_method=fp8.

_说明：_ NVFP4 results in the report refer to the sibling checkpoint and are not measurements made by this project.

## 多模态

| | |
|---|---|
| 模态 | text, image |
| 融合方式 | `native_early` |

**融合方式说明：** Interleaved text-image pretraining with a frozen vision encoder, later unfrozen during SFT. Pixel features merge 2x2 before an MLP projector.

### 视觉编码器

| | |
|---|---|
| 架构 | Pixtral-style vision transformer, 1.6B |
| 层数 | 30 |
| 隐藏维度 | 2048 |
| 中间维度 | 6144 |
| 头数 | 16 |
| patch 大小 | 14 |
| 输入通道数 | 3 |
| 输出维度 → LM | [Unknown/Not Disclosed] |
| 空间合并大小 | [Unknown/Not Disclosed] |
| 时序 patch 大小 | [Unknown/Not Disclosed] |

### Vision token anchor（LM vocab ID）

| | |
|---|---|
| image_token_id | 10 |
| video_token_id | [Unknown/Not Disclosed] |
| vision_start_token_id | [Unknown/Not Disclosed] |
| vision_end_token_id | [Unknown/Not Disclosed] |

## 待解问题（open_questions）

- Total LM training tokens and exact full LR schedule are not disclosed; the vision encoder's 8T-token horizon must not be substituted for them.
- Product-level 1.05T and card-level approximately 1T accounting are preserved as source disagreement rather than resolved by arithmetic.
- Config uses an MLA-style compressed KV path with kv_lora_rank=512 but no q_lora_rank; the missing Q rank remains unknown.

---

_由 `data/extracted/mistral-large-4-1t-a52b.json` 通过 `python -m llm_tech_matrix.extraction.render` 自动生成。请勿直接编辑此文件——修改 JSON 或渲染器。_
