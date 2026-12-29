# GLM-5.3

> English: [glm-5.3.md](./glm-5.3.md)

*Schema 版本: 10*

_章节标题、字段名与样板文字译为中文；字段取值保留源材料原文（多为英文），以避免翻译引入偏差。术语解释见 [docs/glossary/](../../docs/glossary/)。_

## 概览

| | |
|---|---|
| 模型家族 | GLM |
| 发布时间 | 2026-08 |
| 开放程度 | 开放权重 |
| 总参数量 | [Unknown/Not Disclosed] |
| 激活参数量 | [Unknown/Not Disclosed] |

**变体策略（variant policy）：** Public weights inspected at ba32f8c19c8738e2c57c71798c601d477a7bf844; repository-creation month is used when no release date is stated in the model card. Same base model as GLM-5.2; the official card attributes every gain to post-training. The custom GLM-5.3 License includes a security-review condition for Model-as-a-Service businesses above USD 10B annual aggregate revenue. FP8 config and BF16 sibling are distinct precision variants.

## 数据源

- <https://huggingface.co/zai-org/GLM-5.3/raw/ba32f8c19c8738e2c57c71798c601d477a7bf844/README.md>
- <https://huggingface.co/zai-org/GLM-5.3/raw/ba32f8c19c8738e2c57c71798c601d477a7bf844/config.json>
- <https://huggingface.co/zai-org/GLM-5.3/raw/ba32f8c19c8738e2c57c71798c601d477a7bf844/chat_template.jinja>
- <https://huggingface.co/zai-org/GLM-5.3/raw/ba32f8c19c8738e2c57c71798c601d477a7bf844/tokenizer_config.json>
- <https://huggingface.co/zai-org/GLM-5.3/raw/ba32f8c19c8738e2c57c71798c601d477a7bf844/generation_config.json>
- <https://huggingface.co/zai-org/GLM-5.3/raw/ba32f8c19c8738e2c57c71798c601d477a7bf844/LICENSE>
- <https://huggingface.co/api/models/zai-org/GLM-5.3>
- <https://raw.githubusercontent.com/huggingface/transformers/312d00aad03056da5ae56c1302b5db594b92e711/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py>
- <https://raw.githubusercontent.com/huggingface/transformers/312d00aad03056da5ae56c1302b5db594b92e711/docs/source/en/model_doc/glm_moe_dsa.md>
- <https://cookbook.sglang.io/autoregressive/GLM/GLM-5.3>
- <https://recipes.vllm.ai/zai-org/GLM-5.3>
- <https://recipes.vllm.ai/zai-org/GLM-5.3.md>

## 架构

### 骨干网络

| | |
|---|---|
| 层数 | 78 |
| 隐藏维度 | 6144 |
| 上下文窗口 | 1048576 |

### 注意力（MLA）

| | |
|---|---|
| 变体 | MLA |
| 头数 | 64 |
| KV 头数 | [Unknown/Not Disclosed] |
| 头维度 | [Unknown/Not Disclosed] |

**RoPE：** type=`standard`, base=`8000000`

**MLA 特有字段：**

| | |
|---|---|
| kv_lora_rank | 512 |
| q_lora_rank | 2048 |
| qk_nope_head_dim | 192 |
| qk_rope_head_dim | 64 |
| v_head_dim | 256 |

**稀疏注意力：**

| | |
|---|---|
| 类型 | `dsa` |
| 保留条目数（top-k） | 2048 |
| Indexer 头数 | 32 |
| Indexer 头维度 | 128 |

**选择规则：** Top-k entries chosen by the DSA indexer; config uses Full and Shared indexer layers.

_说明：_ IndexShare layer partition is taken from indexer_types.

**跨层共享：**

| 类型 | 共享内容 | 来源层 | 复用层 |
|---|---|---|---|
| `indexshare` | `topk_indices` | [0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70, 74] | [3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 19, 20, 21, 23, 24, 25, 27, 28, 29, 31, 32, 33, 35, 36, 37, 39, 40, 41, 43, 44, 45, 47, 48, 49, 51, 52, 53, 55, 56, 57, 59, 60, 61, 63, 64, 65, 67, 68, 69, 71, 72, 73, 75, 76, 77] |

- **`indexshare`** (topk_indices)
    - _说明：_ Config contains 21 Full and 57 Shared indexers; cross-layer sharing and loop weight sharing are independent mechanisms.

### FFN（hybrid）

**Dense 中间维度：** `12288`

**MoE：**

| | |
|---|---|
| 可路由专家数 | 256 |
| 每 token 激活专家数 | 8 |
| 共享专家数 | 1 |
| 单专家中间维度 | 2048 |

**路由：** Config: scoring_func=sigmoid, topk_method=noaux_tc, topk_group=1, n_group=1, routed_scaling_factor=2.5, norm_topk_prob=True, moe_router_dtype=float32

**层划分：** First 3 dense layers, remaining layers MoE.

### 组件

| | |
|---|---|
| 激活函数 | silu |
| 归一化 | RMSNorm (`rms_norm_eps=1e-05`) |

**Embedding 说明：** vocab_size=154880; tie_word_embeddings=False.

### 辅助模块

**MTP head**

| | |
|---|---|
| 用途 | `multi_token_prediction` |
| 是否随权重发布 | `[Unknown/Not Disclosed]` |

**结构：** num_nextn_predict_layers=1

### 并行 / 基础设施

[Unknown/Not Disclosed]

## 训练

| | |
|---|---|
| 优化器 | [Unknown/Not Disclosed] |
| 训练总 token 数 | [Unknown/Not Disclosed] |

**学习率调度：** [Unknown/Not Disclosed]

**数据配比说明：** [Unknown/Not Disclosed]

### 训练目标（next-token prediction 之外）

**Multi-Token Prediction (MTP)：**

| | |
|---|---|
| 深度（D） | 1 |
| 损失权重调度 | [Unknown/Not Disclosed] |

_共享模块：_ [Unknown/Not Disclosed]

### 对齐

**SFT：** [Unknown/Not Disclosed]

**RL 方法：** [Unknown/Not Disclosed]

**RLAIF：** `[Unknown/Not Disclosed]`

**后训练阶段：**

| # | 名称 | 方法 | 描述 |
|---|---|---|---|
| 1 | GLM-5.3 post-training | `[Unknown/Not Disclosed]` | Card: same GLM-5.2 base; improvements in complex coding and long-horizon tasks come entirely from post-training. |

**推理模式（runtime 可切换）：**

| 名称 | 触发方式 | 描述 |
|---|---|---|
| `reasoning_effort=low` | Pass reasoning_effort="low". | Reasoning level low. |
| `reasoning_effort=high` | Pass reasoning_effort="high". | Reasoning level high. |
| `reasoning_effort=max` | Default. | Reasoning level max. |
| `preserved thinking` | clear_thinking defaults to false. | Prior reasoning is retained; pass clear_thinking=true for chat scenarios. |

- **`reasoning_effort=low`**
    - Kwargs：`reasoning_effort=low`
- **`reasoning_effort=high`**
    - Kwargs：`reasoning_effort=high`
- **`reasoning_effort=max`**
    - Kwargs：`reasoning_effort=max`
- **`preserved thinking`**
    - Kwargs：`clear_thinking=false`

**推理强度（reasoning effort）：**

| | |
|---|---|
| API 参数 | `reasoning_effort` |
| 注入方式 | `prompt_prefix` |
| 刻度 | `discrete` |

| 档位 | 数值 | 默认 | 注入内容 | 说明 |
|---|---|---|---|---|
| `low` | — |  | <\|system\|>Reasoning Effort: Low | — |
| `high` | — |  | <\|system\|>Reasoning Effort: High | — |
| `max` | — | ✓ | <\|system\|>Reasoning Effort: Max | — |

**生效条件：** Always rendered before the message history.

**非法取值的处理：** The template accepts low and high; all other values (including an omitted value) fall back to max.

**Tool-call 协议：**

| | |
|---|---|
| 格式 | `xml-like` |
| 起始 token | `<tool_call>` |
| 结束 token | `</tool_call>` |
| 参数编码方式 | Function name followed by <arg_key> and <arg_value> pairs; tools declared in a <tools> system block. |

### 进阶

**自蒸馏：** [Unknown/Not Disclosed]

**混合精度：** [Unknown/Not Disclosed]

### 量化（发布权重）

| | |
|---|---|
| 权重格式 | `FP8 (e4m3)` |
| 激活格式 | `dynamic scaling` |
| 方法 | `[Unknown/Not Disclosed]` |
| 粒度 | 128 × 128 weight blocks |

**作用范围：** Config exclusion list governs conversion.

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
| 配方 ID | mtp-vllm |

Native parameter-shared NextN/MTP head. SGLang may expose it under EAGLE; that interface name is not the draft architecture.

- [FP8 on 8xH200 (standard)](https://recipes.vllm.ai/zai-org/GLM-5.3.md): --speculative-config.num_speculative_tokens 5

### dspark

| | |
|---|---|
| 草稿权重来源 | separate_checkpoint |
| 草稿模型 | RedHatAI/GLM-5.3-speculator.dspark |
| 配方 ID | dspark-vllm-opt-in |

Explicit opt-in in the vLLM recipe.

- [DSpark (opt-in)](https://recipes.vllm.ai/zai-org/GLM-5.3.md): DSpark is an external confidence-scheduled drafter. Serve zai-org/GLM-5.3 and attach RedHatAI/GLM-5.3-speculator.dspark with eight speculative tokens.

**mtp-vllm:** vLLM five-token MTP recipe

| | |
|---|---|
| 引擎算法 | mtp |
| 草稿 token 数 | 5 |
| token 计数参数 | --speculative-config.num_speculative_tokens |
| 配方默认开启 | [Unknown/Not Disclosed] |
| 引擎 | vllm |
| 适用条件 | — |

| | |
|---|---|
| --speculative-config.method | mtp |
| --speculative-config.num_speculative_tokens | 5 |

**dspark-vllm-opt-in:** External DSpark opt-in

| | |
|---|---|
| 引擎算法 | dspark |
| 草稿 token 数 | 8 |
| token 计数参数 | --speculative-config:num_speculative_tokens |
| 配方默认开启 | False |
| 引擎 | vllm |
| 适用条件 | — |

| | |
|---|---|
| --speculative-config | {"method": "dspark", "model": "RedHatAI/GLM-5.3-speculator.dspark", "num_speculative_tokens": 8} |

## 推理执行规则

评估状态：documented

Each rule preserves source/version/engine scope. Reported deployment policy, inspected implementation and independent runtime measurements are distinct. Missing query limits remain UNKNOWN; a KV window is not treated as a query cap.

### Reuse Full-layer Top-K in Shared layers (`indexshare`)

| | |
|---|---|
| 类型 | index_reuse |
| 阶段 | prefill, decode |
| 物理层 | [3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 19, 20, 21, 23, 24, 25, 27, 28, 29, 31, 32, 33, 35, 36, 37, 39, 40, 41, 43, 44, 45, 47, 48, 49, 51, 52, 53, 55, 56, 57, 59, 60, 61, 63, 64, 65, 67, 68, 69, 71, 72, 73, 75, 76, 77] |
| Cycle | — |
| 操作 | indexer |
| Query 行 | none (current_step) |
| 近似性 | [Unknown/Not Disclosed] |
| 训练适配 | [Unknown/Not Disclosed] |
| 来源范围 | release |
| 实现状态 | code_verified |

**topk_indices:** reuse, read

| | |
|---|---|
| 变体 | current (current_step) |
| Cycle | — |
| 精度 | [Unknown/Not Disclosed] |
| 存储位置 | [Unknown/Not Disclosed] |

**main_kv:** write, read

| | |
|---|---|
| 变体 | all (prompt) |
| Cycle | — |
| 精度 | [Unknown/Not Disclosed] |
| 存储位置 | [Unknown/Not Disclosed] |

Main KV stays layer-local; only selections are reused.

Engine: transformers; hardware: [Unknown/Not Disclosed]

Config-derived counts: 21 Full indexers and 57 Shared layers. Shared layers still execute main attention queries; this is not encoder-only prefill.

**证据:**

- [indexer_types / index_topk_freq](https://huggingface.co/zai-org/GLM-5.3/raw/ba32f8c19c8738e2c57c71798c601d477a7bf844/config.json): "index_topk_freq": 4
- [GlmMoeDsaAttention.__init__ / forward](https://raw.githubusercontent.com/huggingface/transformers/312d00aad03056da5ae56c1302b5db594b92e711/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py): self.indexer = None if self.skip_topk else GlmMoeDsaIndexer(config, layer_idx)

### Share index selections across MTP iterations (`mtp-indexshare`)

| | |
|---|---|
| 类型 | index_reuse |
| 阶段 | speculative_decode |
| 物理层 | — |
| Cycle | — |
| 操作 | indexer |
| Query 行 | — |
| 近似性 | [Unknown/Not Disclosed] |
| 训练适配 | [Unknown/Not Disclosed] |
| 来源范围 | release |
| 实现状态 | reported_only |

Config declares MTP index sharing. The exact engine activation and iteration schedule are not established by the config flag alone.

**证据:**

- [index_share_for_mtp_iteration](https://huggingface.co/zai-org/GLM-5.3/raw/ba32f8c19c8738e2c57c71798c601d477a7bf844/config.json): "index_share_for_mtp_iteration": true

### vLLM five-token MTP recipe (`mtp-vllm`)

| | |
|---|---|
| 类型 | speculative_decoding |
| 阶段 | speculative_decode |
| 物理层 | — |
| Cycle | — |
| 操作 | speculative_draft |
| Query 行 | — |
| 近似性 | [Unknown/Not Disclosed] |
| 训练适配 | [Unknown/Not Disclosed] |
| 来源范围 | engine |
| 实现状态 | reported_only |

Engine: vllm; hardware: 8x NVIDIA H200

| | |
|---|---|
| --speculative-config.method | mtp |
| --speculative-config.num_speculative_tokens | 5 |

An engine recipe, not the number of physical MTP layers. Rust-frontend/tokenizer requirements are scoped to the recipe build.

**证据:**

- [FP8 on 8xH200 (standard)](https://recipes.vllm.ai/zai-org/GLM-5.3.md): --speculative-config.num_speculative_tokens 5

### External DSpark opt-in (`dspark-vllm-opt-in`)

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
| --speculative-config | {"method": "dspark", "model": "RedHatAI/GLM-5.3-speculator.dspark", "num_speculative_tokens": 8} |

External draft must be supplied; this does not replace the native in-checkpoint MTP head or make DSpark the default.

**证据:**

- [DSpark (opt-in)](https://recipes.vllm.ai/zai-org/GLM-5.3.md): DSpark is an external confidence-scheduled drafter. Serve zai-org/GLM-5.3 and attach RedHatAI/GLM-5.3-speculator.dspark with eight speculative tokens.

## 待解问题（open_questions）

- The release-specific pretraining token count, learning-rate schedule and full post-training recipe are not disclosed in the registered sources.
- The card does not restate total or active parameter counts. They remain UNKNOWN instead of being copied from a related model; the same-base relationship is recorded separately.

---

_由 `data/extracted/glm-5.3.json` 通过 `python -m llm_tech_matrix.extraction.render` 自动生成。请勿直接编辑此文件——修改 JSON 或渲染器。_
