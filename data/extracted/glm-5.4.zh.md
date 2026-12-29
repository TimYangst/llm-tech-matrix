# GLM-5.4

> English: [glm-5.4.md](./glm-5.4.md)

*Schema 版本: 10*

_章节标题、字段名与样板文字译为中文；字段取值保留源材料原文（多为英文），以避免翻译引入偏差。术语解释见 [docs/glossary/](../../docs/glossary/)。_

## 概览

| | |
|---|---|
| 模型家族 | GLM |
| 发布时间 | 2026-12 |
| 开放程度 | 开放权重 |
| 总参数量 | [Unknown/Not Disclosed] |
| 激活参数量 | [Unknown/Not Disclosed] |

**变体策略（variant policy）：** Public weights inspected at e123c583d8cea643b7fec941d9b4b925a4ca4c2b; repository-creation month is used when no release date is stated in the model card. First flagship Loop Transformer (official card). Custom GLM-5.4 License: Model-as-a-Service businesses above USD 1B annual aggregate revenue require a Z.AI security review. BF16 and FP8 named repositories also exist.

## 数据源

- <https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/README.md>
- <https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/config.json>
- <https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/chat_template.jinja>
- <https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/tokenizer_config.json>
- <https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/processor_config.json>
- <https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/generation_config.json>
- <https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/LICENSE>
- <https://z.ai/blog/glm-5.4>
- <https://huggingface.co/api/models/zai-org/GLM-5.4>
- <https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4>
- <https://recipes.vllm.ai/zai-org/GLM-5.4>
- <https://recipes.vllm.ai/zai-org/GLM-5.4.md>
- <https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4.md>

## 架构

### 骨干网络

| | |
|---|---|
| 层数 | 78 |
| 隐藏维度 | 6144 |
| 上下文窗口 | 1048576 |

**骨干层循环:**

| | |
|---|---|
| 方法 | loop_transformer |
| 前段层数 | 26 |
| 循环段层数 | 28 |
| 后段层数 | 24 |
| 循环次数 | 2 |

Config: loop_prelude_layers=26, loop_layers=28, loop_coda_layers=24, loop_cycles=2. Thus 78 unique layers execute 106 layer evaluations (26 + 28 × 2 + 24). Repeated evaluations do not increase the unique parameter count. loop_swa_window=128; execution details are not inferred from the config alone.

### 注意力（MLA）

| | |
|---|---|
| 变体 | MLA |
| 头数 | 64 |
| KV 头数 | [Unknown/Not Disclosed] |
| 头维度 | [Unknown/Not Disclosed] |

**RoPE：** type=`mrope`, base=`8000000`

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
| 权重格式 | `mxfp8` |
| 激活格式 | `dynamic scaling` |
| 方法 | `[Unknown/Not Disclosed]` |
| 粒度 | 1 × 32 blocks; scale_fmt=ue8m0 |

_说明：_ Primary config specifies quant_method=mxfp8; the card does not identify a QAT or PTQ recipe.

## 多模态

| | |
|---|---|
| 模态 | text, image, video |
| 融合方式 | `[Unknown/Not Disclosed]` |

**融合方式说明：** GlmLoopForConditionalGeneration ships vision_config and image/video control tokens. The card does not disclose multimodal training chronology.

### 视觉编码器

| | |
|---|---|
| 架构 | glm_loop_vision |
| 层数 | 24 |
| 隐藏维度 | 1024 |
| 中间维度 | 4096 |
| 头数 | 16 |
| patch 大小 | 14 |
| 输入通道数 | 3 |
| 输出维度 → LM | 6144 |
| 空间合并大小 | 2 |
| 时序 patch 大小 | 2 |

_说明：_ Config: image_size=448, projection_intermediate_size=10240

### Vision token anchor（LM vocab ID）

| | |
|---|---|
| image_token_id | 154854 |
| video_token_id | 154855 |
| vision_start_token_id | 154830 |
| vision_end_token_id | 154831 |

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
| 配方 ID | mtp-tp, mtp-dp |

Native parameter-shared NextN/MTP head. SGLang may expose it under EAGLE; that interface name is not the draft architecture.

- [Speculative decoding, caching, routing, and determinism](https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4.md): MegaMoE DP-Attention defaults to 5 steps (5/1/6) ... pure TP defaults to 3 steps (3/1/4)
- [Speculative decoding, caching, routing, and determinism](https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4.md): MegaMoE DP-Attention defaults to 5 steps (5/1/6) ... pure TP defaults to 3 steps (3/1/4)

### dflash

| | |
|---|---|
| 草稿权重来源 | [Unknown/Not Disclosed] |
| 草稿模型 | [Unknown/Not Disclosed] |
| 配方 ID | — |

The vLLM recipe mentions DFlash2, but the inspected Markdown does not give a draft repository or a complete enable command. Keep these details UNKNOWN.

- [NVFP4 on Blackwell](https://recipes.vllm.ai/zai-org/GLM-5.4.md): Verified on one GB300 tray (TP4, with DFlash2)

**mtp-tp:** Built-in NextN MTP (pure tensor parallel serving)

| | |
|---|---|
| 引擎算法 | EAGLE |
| 草稿 token 数 | 4 |
| token 计数参数 | --speculative-num-draft-tokens |
| 配方默认开启 | [Unknown/Not Disclosed] |
| 引擎 | sglang |
| 适用条件 | pure tensor parallel serving |

| | |
|---|---|
| --speculative-algorithm | EAGLE |
| --speculative-eagle-topk | 1 |
| --speculative-num-steps | 3 |
| --speculative-num-draft-tokens | 4 |

**mtp-dp:** Built-in NextN MTP (MegaMoE with DP-Attention)

| | |
|---|---|
| 引擎算法 | EAGLE |
| 草稿 token 数 | 6 |
| token 计数参数 | --speculative-num-draft-tokens |
| 配方默认开启 | [Unknown/Not Disclosed] |
| 引擎 | sglang |
| 适用条件 | MegaMoE with DP-Attention |

| | |
|---|---|
| --speculative-algorithm | EAGLE |
| --speculative-eagle-topk | 1 |
| --speculative-num-steps | 5 |
| --speculative-num-draft-tokens | 6 |

## 推理执行规则

评估状态：documented

Each rule preserves source/version/engine scope. Reported deployment policy, inspected implementation and independent runtime measurements are distinct. Missing query limits remain UNKNOWN; a KV window is not treated as a query cap.

### Reuse Cycle 0 Top-K in Cycle 1 (`loop-cycle1-index-reuse`)

| | |
|---|---|
| 类型 | index_reuse |
| 阶段 | prefill, decode |
| 物理层 | [26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53] |
| Cycle | 1 |
| 操作 | indexer |
| Query 行 | none (current_step) |
| 近似性 | [Unknown/Not Disclosed] |
| 训练适配 | [Unknown/Not Disclosed] |
| 来源范围 | engine |
| 实现状态 | reported_only |

**cycle0_topk_indices:** reuse, read

| | |
|---|---|
| 变体 | current (current_step) |
| Cycle | 0 |
| 精度 | [Unknown/Not Disclosed] |
| 存储位置 | [Unknown/Not Disclosed] |

Engine: sglang; hardware: [Unknown/Not Disclosed]

The engine recipe describes reuse in the recurrent block. The inspected main-branch Transformers/SGLang/vLLM loop-code paths were unavailable, so implementation is reported_only, not code_verified.

**证据:**

- [1. Model introduction / Dual-bank MLA + DSA](https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4.md): Cycle 1 reuses Cycle 0’s sparse Top-K indices

### Read a global Cycle 0 bank and local Cycle 1 bank (`loop-dual-bank`)

| | |
|---|---|
| 类型 | dual_bank_attention |
| 阶段 | prefill, decode |
| 物理层 | [26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53] |
| Cycle | 1 |
| 操作 | attention |
| Query 行 | [Unknown/Not Disclosed] (prompt) |
| 近似性 | [Unknown/Not Disclosed] |
| 训练适配 | [Unknown/Not Disclosed] |
| 来源范围 | engine |
| 实现状态 | reported_only |

128 limits the Cycle 1 KV window; this source does not establish a 128-query prefill tail or skipped full-prompt layers.

**cycle0_global_kv:** read

| | |
|---|---|
| 变体 | all (prompt) |
| Cycle | 0 |
| 精度 | [Unknown/Not Disclosed] |
| 存储位置 | [Unknown/Not Disclosed] |

**cycle1_local_kv:** read

| | |
|---|---|
| 变体 | window ≤ 128 (current_step) |
| Cycle | 1 |
| 精度 | [Unknown/Not Disclosed] |
| 存储位置 | [Unknown/Not Disclosed] |

Engine: sglang; hardware: [Unknown/Not Disclosed]

Requires: `loop-cycle1-index-reuse`

Physical recurrent layers 26–53 come from the disclosed 26/28/24 partition. Do not transfer DeepSeek bounded-replay approximation or encoder-only execution to this model.

**证据:**

- [1. Model introduction / Dual-bank MLA + DSA](https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4.md): attending over both Cycle 0’s full-context KV bank and Cycle 1’s 128-token sliding-window (loop_swa_window = 128) KV bank
- [text_config.loop_swa_window](https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/config.json): "loop_swa_window": 128

### Built-in NextN MTP (pure tensor parallel serving) (`mtp-tp`)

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

Engine: sglang; hardware: NVIDIA Blackwell

| | |
|---|---|
| --speculative-algorithm | EAGLE |
| --speculative-eagle-topk | 1 |
| --speculative-num-steps | 3 |
| --speculative-num-draft-tokens | 4 |

Conditions: pure tensor parallel serving

Loads the in-checkpoint NextN draft without a separate draft-model path. Top-k >1 is rejected. Some long-context recipes disable MTP to reserve KV capacity; these flags are not universal defaults.

**证据:**

- [Speculative decoding, caching, routing, and determinism](https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4.md): MegaMoE DP-Attention defaults to 5 steps (5/1/6) ... pure TP defaults to 3 steps (3/1/4)

### Built-in NextN MTP (MegaMoE with DP-Attention) (`mtp-dp`)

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

Engine: sglang; hardware: NVIDIA Blackwell

| | |
|---|---|
| --speculative-algorithm | EAGLE |
| --speculative-eagle-topk | 1 |
| --speculative-num-steps | 5 |
| --speculative-num-draft-tokens | 6 |

Conditions: MegaMoE with DP-Attention

Loads the in-checkpoint NextN draft without a separate draft-model path. Top-k >1 is rejected. Some long-context recipes disable MTP to reserve KV capacity; these flags are not universal defaults.

**证据:**

- [Speculative decoding, caching, routing, and determinism](https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4.md): MegaMoE DP-Attention defaults to 5 steps (5/1/6) ... pure TP defaults to 3 steps (3/1/4)

### Offload KV and dual-bank DSA state to host memory (`host-hicache`)

| | |
|---|---|
| 类型 | kv_cache |
| 阶段 | prefill, prefix_cache_replay |
| 物理层 | all physical layers |
| Cycle | — |
| 操作 | state_offload |
| Query 行 | — |
| 近似性 | [Unknown/Not Disclosed] |
| 训练适配 | [Unknown/Not Disclosed] |
| 来源范围 | engine |
| 实现状态 | reported_only |

**kv_and_dual_bank_state:** offload, read, reuse

| | |
|---|---|
| 变体 | all (prompt) |
| Cycle | — |
| 精度 | [Unknown/Not Disclosed] |
| 存储位置 | host DRAM / Grace memory |

Engine: sglang; hardware: NVIDIA Blackwell

| | |
|---|---|
| --enable-hierarchical-cache | true |
| --hicache-write-policy | write_back |

Conditions: multi-turn prefix reuse beyond HBM capacity

Host-memory sizing and L3 linker configuration are deployment choices. HiCache size units are memory capacity; they do not imply a 128-token execution limit.

**证据:**

- [3.5 Hierarchical KV cache and external linker](https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4.md): offload evicted L1 KV pages and dual-bank DSA states to host DRAM / Grace memory

## 待解问题（open_questions）

- The release-specific pretraining token count, learning-rate schedule and full post-training recipe are not disclosed in the registered sources.
- The card compares intelligence to 2T–3T models; this is not a disclosed parameter count. Total and active parameters stay UNKNOWN.
- The release blog is a client-rendered shell without extractable article text. The February GLM-5 report cited by the card predates Loop Transformer and is not used as evidence for its training recipe.
- The exact attention/KV-cache behavior between recurrent passes and the placement of loop_swa_window require an authoritative implementation or report.
- The engine recipe documents Cycle 1 Top-K reuse and a local 128-token KV bank, but does not specify query-row pruning, exact pass-wise cache updates or equivalence of numerical implementations. The inspected main-branch loop implementation paths returned 404.
- Engine recipes disagree on parameter accounting (SGLang target/physical/compute-equivalent counts versus vLLM total/active counts). They are not used to fill vendor-undisclosed metadata parameter fields.

---

_由 `data/extracted/glm-5.4.json` 通过 `python -m llm_tech_matrix.extraction.render` 自动生成。请勿直接编辑此文件——修改 JSON 或渲染器。_
