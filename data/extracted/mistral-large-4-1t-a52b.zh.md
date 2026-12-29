# Mistral-Large-4-1T-A52B

> English: [mistral-large-4-1t-a52b.md](./mistral-large-4-1t-a52b.md)

*Schema 版本: 10*

_章节标题、字段名与样板文字译为中文；字段取值保留源材料原文（多为英文），以避免翻译引入偏差。术语解释见 [docs/glossary/](../../docs/glossary/)。_

## 概览

| | |
|---|---|
| 模型家族 | Mistral |
| 发布时间 | 2026-09 |
| 开放程度 | 开放权重 |
| 总参数量 | ~1T |
| 激活参数量 | 49B (52B including embeddings and output layers) |

**变体策略（variant policy）：** Public weights inspected at 6c0166e17ab8a3d504ff1553804abec9fb0993dc; repository-creation month is used when no release date is stated in the model card. Mistral Ecosystem Open-Weight License: operating a Model-as-a-Service business requires a separate commercial license. Official card uses ~3,800 training GPUs; report gives exact 3,840 GB200 GPUs.

## 数据源

- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/README.md>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/config.json>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/params.json>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/chat_template.jinja>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/tokenizer_config.json>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/processor_config.json>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/generation_config.json>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/LICENSE>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/assets/technical_report.pdf>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/assets/technical_report.pdf>
- <https://huggingface.co/api/models/mistralai/Mistral-Large-4-1T-A52B>

## 架构

### 骨干网络

| | |
|---|---|
| 层数 | 72 |
| 隐藏维度 | 6144 |
| 上下文窗口 | 1048576 |

**上下文扩展：**

| | |
|---|---|
| 方法 | yarn |
| 训练最大长度 | [Unknown/Not Disclosed] |
| 扩展最大长度 | 1048576 |
| 倍率 | 2048.0 |
| RoPE 原始最大长度 | 512 |

_说明：_ Config YaRN fields; original_max=512 is a RoPE scaling reference, not the model’s training sequence limit.

### 注意力（MLA）

| | |
|---|---|
| 变体 | MLA |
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

**注意力补充说明：** no_rope_layers repeats [1,1,1,0]; periodic RoPE-bearing layers. Config kv_source_layers points every layer to itself, so no deployed CLA/YOCO reuse is asserted.

**稀疏注意力：**

| | |
|---|---|
| 类型 | `dsa` |
| 保留条目数（top-k） | 2048 |
| Indexer 头数 | 32 |
| Indexer 头维度 | 128 |

**选择规则：** Lightweight indexer selects top-2048 keys; all deployed layers use indexed_attention.

**训练配方：** Technical report §3.2.3: 15.1B-token indexer KL warmup with main model frozen/full attention; then 198B-token joint sparse adaptation.

_说明：_ Initial SWA/CLA/YOCO choices were surgically changed before the deployed checkpoint. Do not index those ablations as deployed adoption.

### FFN（hybrid）

**Dense 中间维度：** `24576`

**MoE：**

| | |
|---|---|
| 可路由专家数 | 128 |
| 每 token 激活专家数 | 4 |
| 共享专家数 | 1 |
| 单专家中间维度 | 6144 |

**路由：** Config: topk_group=1, n_group=1, routed_scaling_factor=1.0

**层划分：** First 1 dense layers, remaining layers MoE.

### 组件

| | |
|---|---|
| 激活函数 | silu |
| 归一化 | RMSNorm (`rms_norm_eps=1e-05`) |

**Embedding 说明：** vocab_size=204800; tie_word_embeddings=False.

### 辅助模块

**DSpark draft head**

| | |
|---|---|
| 用途 | `speculative_decoding` |
| 是否随权重发布 | `True` |

**结构：** 3 dense MLA layers in BF16, proposing 3 tokens with a recurrent Markov head (card).

### 并行 / 基础设施

[Unknown/Not Disclosed]

## 训练

| | |
|---|---|
| 优化器 | AdamW pretraining (betas 0.975,0.975); Muon RL (momentum 0.95, 10 Newton–Schulz iterations). |
| 训练总 token 数 | [Unknown/Not Disclosed] |

**学习率调度：** Pretraining: scaling-law predicted peak LR and batch ramp-up. RL: 25-step warmup, constant LR 8e-7, no weight decay, gradient norm clipping 10 (report §4.4.1).

**数据配比：**

| | |
|---|---|
| phase1_web | 56.3% |
| phase1_docs | 18.7% |
| phase1_code | 16.9% |
| phase1_misc | 8.1% |
| phase2_web | 32% |
| phase2_docs | 19% |
| phase2_code | 39% |
| phase2_misc | 10% |

**数据配比说明：** Report §2.2: 65% broad multilingual/multimodal phase; 35% higher-quality STEM-focused phase, 4K→40K sequence length. Vision-encoder 8T tokens and RL 162.5B output tokens are separate budgets, not total LM pretraining tokens.

### 对齐

**SFT：** Vision encoder frozen in LM pretraining, unfrozen for SFT; SFT recipe selected with a scaling ladder.

**RL 方法：** CISPO-style REINFORCE with capped importance weights; asynchronous rollout/trainer pipeline.

**RLAIF：** `[Unknown/Not Disclosed]`

**后训练阶段：**

| # | 名称 | 方法 | 描述 |
|---|---|---|---|
| 1 | Midtraining and SFT | `SFT` | Vision encoder frozen in LM pretraining, unfrozen for SFT; SFT recipe selected with a scaling ladder. |
| 2 | Joint RL | `CISPO` | 5.36M rollouts, 162.5B output tokens; execution checks, LLM judges, reward model and programmatic signals; per-segment advantage correction. |
| 3 | Multi-teacher distillation | `On-policy distillation` | Technical report: teachers with different competence levels yield high/medium/low reasoning behavior in one model. |

**推理模式（runtime 可切换）：**

| 名称 | 触发方式 | 描述 |
|---|---|---|
| `reasoning_effort=low` | Pass reasoning_effort="low". | Reasoning level low. |
| `reasoning_effort=medium` | Pass reasoning_effort="medium". | Reasoning level medium. |
| `reasoning_effort=high` | Default. | Reasoning level high. |

- **`reasoning_effort=low`**
    - Kwargs：`reasoning_effort=low`
- **`reasoning_effort=medium`**
    - Kwargs：`reasoning_effort=medium`
- **`reasoning_effort=high`**
    - Kwargs：`reasoning_effort=high`

**推理强度（reasoning effort）：**

| | |
|---|---|
| API 参数 | `reasoning_effort` |
| 注入方式 | `typed_option_message` |
| 刻度 | `discrete` |

| 档位 | 数值 | 默认 | 注入内容 | 说明 |
|---|---|---|---|---|
| `low` | — |  | [MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS] (may also include json_schema) | — |
| `medium` | — |  | [MODEL_SETTINGS]{"reasoning_effort": "medium"}[/MODEL_SETTINGS] (may also include json_schema) | — |
| `high` | — | ✓ | [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS] (may also include json_schema) | — |

**生效条件：** Per-request reasoning; exact wire encoding is taken from the template when available.

**非法取值的处理：** Template raises an exception unless the value is low, medium or high; missing/null defaults to high.

**训练方法：** Three-teacher on-policy distillation (technical report §4.5.2).

**Tool-call 协议：**

| | |
|---|---|
| 格式 | `function-call-token` |
| 起始 token | `[TOOL_CALLS]` |
| 结束 token | `[Unknown/Not Disclosed]` |
| 参数编码方式 | Mistral function-call format; exact template tokens recorded from pinned chat_template.jinja. |

**服务端解析器参数：**

- `--tool-call-parser`: `mistral`
- `--reasoning-parser`: `mistral`

### 进阶

**自蒸馏：** High-effort teacher is the initialization checkpoint; medium/low teachers come from length-penalized RL (report §4.5.2).

**混合精度：** Fine-grained FP8 training; FP8 inference and blockwise scales match rollout and trainer.

### 量化（发布权重）

| | |
|---|---|
| 权重格式 | `fp8` |
| 激活格式 | `dynamic scaling` |
| 方法 | `[Unknown/Not Disclosed]` |
| 粒度 | 128 × 128 weight blocks |

**作用范围：** Primary checkpoint; NVFP4 sibling separately released.

_说明：_ Config and report disclose FP8 without specifying its exponent/mantissa format. The separately released NVFP4 sibling is not the primary checkpoint.

**稳定性 trick：** Router replay, blockwise FP8 scales and retokenization handling address asynchronous train–inference mismatch.

## 多模态

| | |
|---|---|
| 模态 | text, image |
| 融合方式 | `native_early` |

**融合方式说明：** Vision encoder and language backbone are shipped together in the conditional-generation checkpoint; projector shape comes from the config.

### 视觉编码器

| | |
|---|---|
| 架构 | Pixtral / NaViT-style encoder trained from scratch; 1.6B parameters, 8T-token captioning pretraining (report §2.3.2). |
| 层数 | 30 |
| 隐藏维度 | 2048 |
| 中间维度 | 6144 |
| 头数 | 16 |
| patch 大小 | 14 |
| 输入通道数 | 3 |
| 输出维度 → LM | 6144 |
| 空间合并大小 | [Unknown/Not Disclosed] |
| 时序 patch 大小 | [Unknown/Not Disclosed] |

_说明：_ Config: image_size=1540

### Vision token anchor（LM vocab ID）

| | |
|---|---|
| image_token_id | 10 |
| video_token_id | [Unknown/Not Disclosed] |
| vision_start_token_id | [Unknown/Not Disclosed] |
| vision_end_token_id | [Unknown/Not Disclosed] |

## 推测解码：官方指导

| | |
|---|---|
| 评估状态 | documented |
| 模型是否默认开启 | [Unknown/Not Disclosed] |

Native draft design, framework algorithm name, physical module count, drafted-token count and recipe default are separate fields. No model-wide default-on behavior is inferred; hardware/workload-specific recipes can enable or disable speculation.

### dspark

| | |
|---|---|
| 草稿权重来源 | in_checkpoint |
| 草稿模型 | [Unknown/Not Disclosed] |
| 配方 ID | dspark-vllm, dspark-sglang |

- [Speculative decoding (DSpark)](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/README.md): --speculative-config '{"method": "dspark", "num_speculative_tokens": 3}'
- [SGLang / Serve the Model](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/README.md): --speculative-algorithm DSPARK

**dspark-vllm:** Enable embedded DSpark with vLLM

| | |
|---|---|
| 引擎算法 | dspark |
| 草稿 token 数 | 3 |
| token 计数参数 | --speculative-config:num_speculative_tokens |
| 配方默认开启 | False |
| 引擎 | vllm |
| 适用条件 | — |

| | |
|---|---|
| --speculative-config | {"method": "dspark", "num_speculative_tokens": 3} |

**dspark-sglang:** SGLang DSpark recipe

| | |
|---|---|
| 引擎算法 | DSPARK |
| 草稿 token 数 | 3 |
| token 计数参数 | [Unknown/Not Disclosed] |
| 配方默认开启 | True |
| 引擎 | sglang |
| 适用条件 | — |

| | |
|---|---|
| --speculative-algorithm | DSPARK |
| --max-running-requests | 64 |

## 推理执行规则

评估状态：documented

Only source-documented inference guidance is asserted.

### Enable embedded DSpark with vLLM (`dspark-vllm`)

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

Engine: vllm; hardware: [Unknown/Not Disclosed]

| | |
|---|---|
| --speculative-config | {"method": "dspark", "num_speculative_tokens": 3} |

Card instructs adding the argument to the base command; three dense MLA BF16 draft layers propose three tokens.

**证据:**

- [Speculative decoding (DSpark)](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/README.md): --speculative-config '{"method": "dspark", "num_speculative_tokens": 3}'

### SGLang DSpark recipe (`dspark-sglang`)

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
| --speculative-algorithm | DSPARK |
| --max-running-requests | 64 |

Speculation is on in this card recipe; removing DSPARK serves without speculation. The target is not claimed to change.

**证据:**

- [SGLang / Serve the Model](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/README.md): --speculative-algorithm DSPARK

## 待解问题（open_questions）

- The total LM pretraining token count, complete phase budgets and pretraining peak learning rate are not disclosed; the report separately specifies the RL learning-rate schedule.
- The report contains architecture ablations and surgery. Only the shipped all-DSA, self-owned KV configuration is indexed as adoption.

---

_由 `data/extracted/mistral-large-4-1t-a52b.json` 通过 `python -m llm_tech_matrix.extraction.render` 自动生成。请勿直接编辑此文件——修改 JSON 或渲染器。_
