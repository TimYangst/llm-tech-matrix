# NVIDIA Nemotron 3.5 Bolt E2B (BF16)

> English: [nemotron-3.5-bolt-e2b-bf16.md](./nemotron-3.5-bolt-e2b-bf16.md)

*Schema 版本: 8*

_章节标题、字段名与样板文字译为中文；字段取值保留源材料原文（多为英文），以避免翻译引入偏差。术语解释见 [docs/glossary/](../../docs/glossary/)。_

## 概览

| | |
|---|---|
| 模型家族 | Nemotron |
| 发布时间 | 2026-12 |
| 开放程度 | 开放权重 |
| 总参数量 | 5B |
| 激活参数量 | 2B effective (vendor terminology; dense, not top-k expert activation) |

**变体策略（variant policy）：** BF16 Gemma-4-E2B-it derivative released December 4 under OpenMDW-1.1 (base Gemma 4 terms also described in the card). The 2GB GGUF sibling is separate. Vendor declares text input/output and explicitly disables image/video/audio in its serving recipe even though inherited multimodal configs remain in config.json.

## 数据源

- <https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16/resolve/a72c56a64fbff24246ca8ffb44e7e445c1d08631/config.json>
- <https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16/resolve/a72c56a64fbff24246ca8ffb44e7e445c1d08631/README.md>
- <https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16/resolve/a72c56a64fbff24246ca8ffb44e7e445c1d08631/chat_template.jinja>
- <https://huggingface.co/api/models/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16>
- <https://raw.githubusercontent.com/huggingface/transformers/4e572ec9c9b543a15b5cacdb775037f6d43ea845/src/transformers/models/gemma4/modeling_gemma4.py>

## 架构

### 骨干网络

| | |
|---|---|
| 层数 | 35 |
| 隐藏维度 | 1536 |
| 上下文窗口 | 65536 |

**上下文说明：** Card and reference serving command use a 65536-token total sequence cap; card separately says up to 64K input and up to 64K output. Inherited max_position_embeddings=131072 is retained here as a config discrepancy, not silently advertised as validated input+output capacity.

### 注意力（hybrid）

| | |
|---|---|
| 变体 | hybrid |
| 头数 | 8 |
| KV 头数 | 1 |
| 头维度 | 512 |

**RoPE：** type=`standard`, base=`[Unknown/Not Disclosed]`

RoPE scaling：

```json
{
  "full_attention": {
    "partial_rotary_factor": 0.25,
    "rope_theta": 1000000.0,
    "rope_type": "proportional"
  },
  "sliding_attention": {
    "rope_theta": 10000.0,
    "rope_type": "default"
  }
}
```

**混合注意力变体：**

| 名称 | 家族 | Q 头数 | KV 头数 | 头维度 | RoPE | 说明 |
|---|---|---|---|---|---|---|
| `sliding_window_attention` | `sliding_window` | 8 | 1 | 256 | Default RoPE theta 10000. | 28 sliding blocks, window 512. |
| `gqa` | `gqa` | 8 | 1 | 512 | Proportional partial RoPE theta 1000000, partial_rotary_factor=0.25. | 7 global blocks. |

**层模式：** Four sliding-attention layers followed by one global layer, repeated seven times.

**注意力补充说明：** No MoE: enable_moe_block=false; expert counts are null. The card's effective count must not be interpreted as sparse expert activation.

**跨层共享：**

| 类型 | 共享内容 | 来源层 | 复用层 |
|---|---|---|---|
| `cla` | `kv` | [Unknown/Not Disclosed] | [Unknown/Not Disclosed] |

- **`cla`** (kv)
    - _说明：_ Config num_kv_shared_layers=20. Pinned Transformers implementation reuses the last non-sharing KV state of the matching attention type; exact IDs are not reconstructed from an unregistered config implementation.

### FFN（dense）

**Dense 中间维度：** `6144 base; 12288 on KV-reuse layers (use_double_wide_mlp=true)`

**层划分：** All FFNs are dense. Pinned Gemma4 implementation doubles the base intermediate width on KV-reuse layers; config reserves 20 of 35 layers for KV sharing.

### 组件

| | |
|---|---|
| 激活函数 | GELU (gelu_pytorch_tanh). |
| 归一化 | RMSNorm epsilon 1e-6; final logit softcap 30. |

**Embedding 说明：** Tied vocabulary 262144. Per-layer token inputs have width 256; their lookup capacity contributes to total versus effective parameter accounting.

### 记忆模块

**Gemma per-layer token inputs**

| | |
|---|---|
| 类型 | `per_layer_embedding` |
| 参数量 | [Unknown/Not Disclosed] |
| 注入层 | [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34] |

**寻址方式：** Token-ID lookup (not n-gram hashing); per-layer input path in pinned Gemma4 implementation.

**表配置：** hidden_size_per_layer_input=256; vocab_size_per_layer_input=262144; gated projection into the 1536-wide hidden stream.

_说明：_ This is separate from ordinary token embeddings. The model card does not separately quantify these parameters.

### 并行 / 基础设施

[Unknown/Not Disclosed]

## 训练

| | |
|---|---|
| 优化器 | [Unknown/Not Disclosed] |
| 训练总 token 数 | [Unknown/Not Disclosed] |

**学习率调度：** [Unknown/Not Disclosed]

**数据配比说明：** Post-training data cutoff May 2026. The card's >20T-token dataset inventory is not a measurement of this derivative's additional post-training tokens.

### 对齐

**SFT：** [Unknown/Not Disclosed]

**RL 方法：** On-policy distillation from Nemotron 3.5 Bolt E4B-BF16; same environments as the teacher's GRPO training, without evidence that E2B itself ran GRPO.

**RLAIF：** `[Unknown/Not Disclosed]`

**后训练阶段：**

| # | 名称 | 方法 | 描述 |
|---|---|---|---|
| 1 | Teacher on-policy distillation | `distillation` | Further post-train Gemma-4-E2B-it from Bolt E4B teacher on a reward-reprofiled environment blend using NeMo RL and NeMo Gym. |

**推理模式（runtime 可切换）：**

| 名称 | 触发方式 | 描述 |
|---|---|---|
| `thinking` | enable_thinking=true | Thinking mode; runtime thinking budget is separately controllable. |
| `non-thinking` | enable_thinking=false | Direct-answer mode. |
| `conversational` | conversational_mode=true | Low-latency conversational prompt behavior, independent of the thinking toggle. |

- **`thinking`**
    - Kwargs：`enable_thinking=true`
    - 推荐采样参数：`temperature=1.0`, `top_p=0.95`
- **`non-thinking`**
    - Kwargs：`enable_thinking=false`
    - 推荐采样参数：`temperature=1.0`, `top_p=0.95`
- **`conversational`**
    - Kwargs：`conversational_mode=true`

### 进阶

**自蒸馏：** [Unknown/Not Disclosed]

**混合精度：** [Unknown/Not Disclosed]

## 待解问题（open_questions）

- Card total/effective count is 5B/2B; this is a dense Gemma-derived decoder, not a MoE active-parameter pair.
- The release serving cap is 64K, while inherited config permits 128K positions. No independent long-context run was performed.
- Carried vision/audio configs do not establish supported multimodal inputs for the text-only release.
- Post-training token count, optimizer, learning-rate schedule, and exact parameter accounting are undisclosed.

---

_由 `data/extracted/nemotron-3.5-bolt-e2b-bf16.json` 通过 `python -m llm_tech_matrix.extraction.render` 自动生成。请勿直接编辑此文件——修改 JSON 或渲染器。_
