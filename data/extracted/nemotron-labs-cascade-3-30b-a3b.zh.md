# Nemotron-Labs-Cascade-3-30B-A3B

> English: [nemotron-labs-cascade-3-30b-a3b.md](./nemotron-labs-cascade-3-30b-a3b.md)

*Schema 版本: 10*

_章节标题、字段名与样板文字译为中文；字段取值保留源材料原文（多为英文），以避免翻译引入偏差。术语解释见 [docs/glossary/](../../docs/glossary/)。_

## 概览

| | |
|---|---|
| 模型家族 | NVIDIA |
| 发布时间 | 2026-12 |
| 开放程度 | 开放权重 |
| 总参数量 | 30B |
| 激活参数量 | 3B |

**变体策略（variant policy）：** Public weights inspected at 382ac0c782af4bf77e1648df08cbfd219b99dcf1; repository-creation month is used when no release date is stated in the model card. Post-trained from NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16; OpenMDW-1.1. This is an NVIDIA Labs research release.

## 数据源

- <https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/raw/382ac0c782af4bf77e1648df08cbfd219b99dcf1/README.md>
- <https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/raw/382ac0c782af4bf77e1648df08cbfd219b99dcf1/config.json>
- <https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/raw/382ac0c782af4bf77e1648df08cbfd219b99dcf1/chat_template.jinja>
- <https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/raw/382ac0c782af4bf77e1648df08cbfd219b99dcf1/tokenizer_config.json>
- <https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/raw/382ac0c782af4bf77e1648df08cbfd219b99dcf1/generation_config.json>
- <https://huggingface.co/api/models/nvidia/Nemotron-Labs-Cascade-3-30B-A3B>

## 架构

### 骨干网络

| | |
|---|---|
| 层数 | 52 |
| 隐藏维度 | 2688 |
| 上下文窗口 | 1048576 |

### 注意力（hybrid）

| | |
|---|---|
| 变体 | hybrid |
| 头数 | 32 |
| KV 头数 | 2 |
| 头维度 | 128 |

**RoPE：** type=`standard`, base=`10000`

**混合注意力变体：**

| 名称 | 家族 | Q 头数 | KV 头数 | 头维度 | RoPE | 说明 |
|---|---|---|---|---|---|---|
| `mamba2` | `other` | 64 | [Unknown/Not Disclosed] | 64 | — | State-space path: ssm_state_size=128, conv kernel=4. |
| `gqa` | `gqa` | 32 | 2 | 128 | — | — |

**层模式：** Raw hybrid_override_pattern: MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME

**注意力补充说明：** Mamba2 state-space blocks are kept distinct from attention; num_hidden_layers=52 counts heterogeneous sublayers.

### FFN（moe）

**MoE：**

| | |
|---|---|
| 可路由专家数 | 128 |
| 每 token 激活专家数 | 6 |
| 共享专家数 | 1 |
| 单专家中间维度 | 1856 |

**路由：** Config: topk_group=1, n_group=1, routed_scaling_factor=2.5, norm_topk_prob=True

### 组件

| | |
|---|---|
| 激活函数 | Squared ReLU FFN (mlp_hidden_act=relu2); SiLU Mamba path. |
| 归一化 | [Unknown/Not Disclosed] |

**Embedding 说明：** vocab_size=131072; tie_word_embeddings=False.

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

**RL 方法：** Cascade RL + multi-domain on-policy distillation (MOPD).

**RLAIF：** `[Unknown/Not Disclosed]`

**后训练阶段：**

| # | 名称 | 方法 | 描述 |
|---|---|---|---|
| 1 | Cascade-3 post-training | `Cascade RL + MOPD` | Nearly 1M environments/tasks across SWE, terminal, frontend, cybersecurity and 3D creation (card). |

**推理模式（runtime 可切换）：**

| 名称 | 触发方式 | 描述 |
|---|---|---|
| `thinking` | enable_thinking=true | Generation prefix ends with <think>. |
| `instruct` | enable_thinking=false | Generation prefix ends with <think></think>. |
| `history reasoning truncation` | truncate_history_thinking=true | Removes reasoning before latest user message; reasoning retained by default. |

- **`thinking`**
    - Kwargs：`enable_thinking=true`
- **`instruct`**
    - Kwargs：`enable_thinking=false`
- **`history reasoning truncation`**
    - Kwargs：`truncate_history_thinking=true`

**Tool-call 协议：**

| | |
|---|---|
| 格式 | `xml-like` |
| 起始 token | `<tool_call>` |
| 结束 token | `</tool_call>` |
| 参数编码方式 | Nested <function=NAME> and <parameter=NAME> blocks (pinned template). |

### 进阶

**自蒸馏：** [Unknown/Not Disclosed]

**混合精度：** [Unknown/Not Disclosed]

## 推测解码：官方指导

| | |
|---|---|
| 评估状态 | not_found |
| 模型是否默认开启 | [Unknown/Not Disclosed] |

No draft architecture or speculative-decoding instruction was identified in the inspected card/config. This is a scoped absence, not a claim of unsupported inference.

## 推理执行规则

评估状态：not_assessed

Only speculative-decoding guidance was inspected in this follow-up.

## 待解问题（open_questions）

- The release-specific pretraining token count, learning-rate schedule and full post-training recipe are not disclosed in the registered sources.

---

_由 `data/extracted/nemotron-labs-cascade-3-30b-a3b.json` 通过 `python -m llm_tech_matrix.extraction.render` 自动生成。请勿直接编辑此文件——修改 JSON 或渲染器。_
