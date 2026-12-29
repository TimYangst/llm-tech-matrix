# Nemotron-Labs-Cascade-3-30B-A3B

> 中文版：[nemotron-labs-cascade-3-30b-a3b.zh.md](./nemotron-labs-cascade-3-30b-a3b.zh.md)

*Schema version: 10*

## Overview

| | |
|---|---|
| Family | NVIDIA |
| Released | 2026-12 |
| Openness | Open weights |
| Total parameters | 30B |
| Active parameters | 3B |

**Variant policy:** Public weights inspected at 382ac0c782af4bf77e1648df08cbfd219b99dcf1; repository-creation month is used when no release date is stated in the model card. Post-trained from NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16; OpenMDW-1.1. This is an NVIDIA Labs research release.

## Sources

- <https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/raw/382ac0c782af4bf77e1648df08cbfd219b99dcf1/README.md>
- <https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/raw/382ac0c782af4bf77e1648df08cbfd219b99dcf1/config.json>
- <https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/raw/382ac0c782af4bf77e1648df08cbfd219b99dcf1/chat_template.jinja>
- <https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/raw/382ac0c782af4bf77e1648df08cbfd219b99dcf1/tokenizer_config.json>
- <https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/raw/382ac0c782af4bf77e1648df08cbfd219b99dcf1/generation_config.json>
- <https://huggingface.co/api/models/nvidia/Nemotron-Labs-Cascade-3-30B-A3B>

## Architecture

### Backbone

| | |
|---|---|
| Layers | 52 |
| Hidden dim | 2688 |
| Context window | 1048576 |

### Attention (hybrid)

| | |
|---|---|
| Variant | hybrid |
| Heads | 32 |
| KV heads | 2 |
| Head dim | 128 |

**RoPE:** type=`standard`, base=`10000`

**Hybrid attention variants:**

| Name | Family | Q heads | KV heads | Head dim | RoPE | Notes |
|---|---|---|---|---|---|---|
| `mamba2` | `other` | 64 | [Unknown/Not Disclosed] | 64 | — | State-space path: ssm_state_size=128, conv kernel=4. |
| `gqa` | `gqa` | 32 | 2 | 128 | — | — |

**Layer pattern:** Raw hybrid_override_pattern: MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME

**Attention notes:** Mamba2 state-space blocks are kept distinct from attention; num_hidden_layers=52 counts heterogeneous sublayers.

### FFN (moe)

**MoE:**

| | |
|---|---|
| Routed experts | 128 |
| Active experts per token | 6 |
| Shared experts | 1 |
| Per-expert intermediate size | 1856 |

**Routing:** Config: topk_group=1, n_group=1, routed_scaling_factor=2.5, norm_topk_prob=True

### Components

| | |
|---|---|
| Activation | Squared ReLU FFN (mlp_hidden_act=relu2); SiLU Mamba path. |
| Normalization | [Unknown/Not Disclosed] |

**Embedding notes:** vocab_size=131072; tie_word_embeddings=False.

### Parallelism / infra

[Unknown/Not Disclosed]

## Training

| | |
|---|---|
| Optimizer | [Unknown/Not Disclosed] |
| Total training tokens | [Unknown/Not Disclosed] |

**LR schedule:** [Unknown/Not Disclosed]

**Data mix notes:** [Unknown/Not Disclosed]

### Alignment

**SFT:** [Unknown/Not Disclosed]

**RL method:** Cascade RL + multi-domain on-policy distillation (MOPD).

**RLAIF:** `[Unknown/Not Disclosed]`

**Post-training stages:**

| # | Name | Method | Description |
|---|---|---|---|
| 1 | Cascade-3 post-training | `Cascade RL + MOPD` | Nearly 1M environments/tasks across SWE, terminal, frontend, cybersecurity and 3D creation (card). |

**Inference modes (runtime-switchable):**

| Name | Trigger | Description |
|---|---|---|
| `thinking` | enable_thinking=true | Generation prefix ends with <think>. |
| `instruct` | enable_thinking=false | Generation prefix ends with <think></think>. |
| `history reasoning truncation` | truncate_history_thinking=true | Removes reasoning before latest user message; reasoning retained by default. |

- **`thinking`**
    - Kwargs: `enable_thinking=true`
- **`instruct`**
    - Kwargs: `enable_thinking=false`
- **`history reasoning truncation`**
    - Kwargs: `truncate_history_thinking=true`

**Tool-call protocol:**

| | |
|---|---|
| Format | `xml-like` |
| Start token | `<tool_call>` |
| End token | `</tool_call>` |
| Arguments schema | Nested <function=NAME> and <parameter=NAME> blocks (pinned template). |

### Advanced

**Self-distillation:** [Unknown/Not Disclosed]

**Mixed precision:** [Unknown/Not Disclosed]

## Speculative decoding: official guidance

| | |
|---|---|
| Assessment | not_found |
| Model-wide default enabled | [Unknown/Not Disclosed] |

No draft architecture or speculative-decoding instruction was identified in the inspected card/config. This is a scoped absence, not a claim of unsupported inference.

## Inference execution

Assessment: not_assessed

Only speculative-decoding guidance was inspected in this follow-up.

## Open questions

- The release-specific pretraining token count, learning-rate schedule and full post-training recipe are not disclosed in the registered sources.

---

_Generated from `data/extracted/nemotron-labs-cascade-3-30b-a3b.json` by `python -m llm_tech_matrix.extraction.render`. Edit the JSON, not this file._
