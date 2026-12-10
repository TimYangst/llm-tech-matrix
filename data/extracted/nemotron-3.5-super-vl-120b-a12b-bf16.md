# NVIDIA Nemotron 3.5 Super VL 120B-A12B (BF16)

> 中文版：[nemotron-3.5-super-vl-120b-a12b-bf16.zh.md](./nemotron-3.5-super-vl-120b-a12b-bf16.zh.md)

*Schema version: 8*

## Overview

| | |
|---|---|
| Family | Nemotron |
| Released | 2026-10 |
| Openness | Open weights |
| Total parameters | 120B (vendor rounded figure) |
| Active parameters | 12B |

**Variant policy:** BF16 full-precision post-trained vision-language reference, released October 15 under OpenMDW-1.1. Base and NVFP4 siblings are separate artifacts. Super combines Mamba-2, attention and MoE; Gemma-derived Bolt is a different architecture, despite sharing the Nemotron 3.5 brand.

## Sources

- <https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/resolve/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe/config.json>
- <https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/resolve/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe/README.md>
- <https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/resolve/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe/chat_template.jinja>
- <https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/resolve/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe/configuration_nemotron_h_omni.py>
- <https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/resolve/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe/modeling_nemotron_h_omni.py>
- <https://huggingface.co/api/models/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16>
- <https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf>

## Architecture

### Backbone

| | |
|---|---|
| Layers | [Unknown/Not Disclosed] |
| Hidden dim | 4096 |
| Context window | 1048576 |

**Context notes:** Config has 1,048,576 maximum positions. num_hidden_layers=88 counts heterogeneous blocks, not 88 attention-plus-FFN transformer layers.

### Attention (hybrid)

| | |
|---|---|
| Variant | hybrid |
| Heads | 32 |
| KV heads | 2 |
| Head dim | 128 |

**RoPE:** type=`[Unknown/Not Disclosed]`, base=`[Unknown/Not Disclosed]`

**Hybrid attention variants:**

| Name | Family | Q heads | KV heads | Head dim | RoPE | Notes |
|---|---|---|---|---|---|---|
| `mamba2` | `state_space` | 128 | [Unknown/Not Disclosed] | 64 | — | 40 Mamba-2 blocks; state size 128, 8 groups, convolution width 4, float32 recurrent cache. |
| `gqa` | `gqa` | 32 | 2 | 128 | — | 8 attention blocks in the 88-block stack. |

**Layer pattern:** Config layers_block_type: 40 mamba + 40 moe + 8 attention blocks. Exact sequence retained in the source config.

**Attention notes:** No RoPE configuration is exposed; its absence alone is not used to assert a positional-encoding mechanism.

### FFN (moe)

**MoE:**

| | |
|---|---|
| Routed experts | 512 |
| Active experts per token | 22 |
| Shared experts | 1 |
| Per-expert intermediate size | 2688 |
| Routed-expert latent dim | 1024 |

**Routing:** Top-22 routed experts, probabilities normalized; routed_scaling_factor=5.0; shared expert intermediate width 5376.

**Layer partition:** 40 standalone latent-MoE blocks interleaved with 40 Mamba-2 and 8 attention blocks.

### Components

| | |
|---|---|
| Activation | ReLU-squared MoE FFN (mlp_hidden_act=relu2); SiLU Mamba path. |
| Normalization | Config layer_norm_epsilon=1e-5. |

**Embedding notes:** Vocabulary 131072, untied embeddings.

### Auxiliary modules

**Recursively shared MTP head**

| | |
|---|---|
| Purpose | `multi_token_prediction` |
| Shipped in checkpoint | `True` |

**Architecture:** One next-token-prediction head with attention+MoE block pattern; recursively applied for multiple draft tokens.

_Notes:_ Head is warmed up against a frozen backbone and boosted after post-training; module depth differs from recursive prediction count.

### Parallelism / infra

[Unknown/Not Disclosed]

## Training

| | |
|---|---|
| Optimizer | SFT (report section 3.1): Adam, beta1=0.9, beta2=0.95, weight_decay=0.1. Optimizer for other stages: [Unknown/Not Disclosed]. |
| Total training tokens | [Unknown/Not Disclosed] |

**LR schedule:** SFT (report section 3.1): warm up over 100 packed-sample-equivalents (approximately 9100 original records) to 1e-5, then constant. No single all-stage schedule is asserted.

**Data mix notes:** Initialized from Nemotron 3 Super Base. Card names 100B-token MTP warm-up, 1T distillation, 100B Indic continued pretraining, 35B context extension and 9B long-context recovery. SWE mid-training conflicts: 67B in card versus 65.4B in report. No aggregate inherited-base token budget is asserted.

### Training objectives (beyond next-token prediction)

**Multi-Token Prediction (MTP):**

| | |
|---|---|
| Depth (D) | [Unknown/Not Disclosed] |
| Loss weight schedule | [Unknown/Not Disclosed] |

_Shared modules:_ Recursively shared MTP head; rollout depth is configurable, not the head-layer count.

### Alignment

**SFT:** Two-stage joint language/vision SFT on reasoning, code, tools, chat, safety and long-context examples; packed sequences up to 524288.

**RL method:** RLVR and RLHF, followed by specialized-teacher training and multi-teacher on-policy distillation.

**RLAIF:** `[Unknown/Not Disclosed]`

**Post-training stages:**

| # | Name | Method | Description |
|---|---|---|---|
| 1 | Vision-language training | `continued_pretraining` | Attach C-RADIO encoder and connector to the language backbone. |
| 2 | Supervised fine-tuning | `sft` | Joint language/vision two-stage SFT. |
| 3 | RL and teacher consolidation | `rl+distillation` | RLVR/RLHF, specialized teachers and multi-teacher OPD. |
| 4 | MTP boosting | `distillation` | Further train shared MTP head against frozen post-trained backbone. |

**Inference modes (runtime-switchable):**

| Name | Trigger | Description |
|---|---|---|
| `regular` | enable_thinking=true, medium_effort=false (defaults) | Regular reasoning; runtime token budget is an independent control. |
| `medium-effort` | enable_thinking=true, medium_effort=true | Last user message receives the efficient reasoning suffix. |
| `reasoning-off` | enable_thinking=false | Template inserts an empty thinking block. |

- **`regular`**
    - Kwargs: `enable_thinking=true`, `medium_effort=false`
- **`medium-effort`**
    - Kwargs: `enable_thinking=true`, `medium_effort=true`
- **`reasoning-off`**
    - Kwargs: `enable_thinking=false`

**Reasoning effort:**

| | |
|---|---|
| API parameter | `medium_effort (chat-template kwarg; enable_thinking controls off)` |
| Delivery | `other` |
| Scale | `discrete` |

| Level | Numeric value | Default | Rendering | Notes |
|---|---|---|---|---|
| `regular` | — | ✓ | none | — |
| `medium-effort` | — |  | <br><br>{reasoning effort: efficient} | — |
| `reasoning-off` | — |  | <think></think> | — |

**Applies when:** Efficient suffix appended to the last user message when medium_effort is true. enable_thinking separately selects whether the generation prompt opens thinking.

**Training method:** Report section 3.9: medium-effort SFT traces from Kimi K3 low effort, followed by RL with about 4% medium-effort prompts and length-adjusted rewards; truncated reasoning traces prepare runtime budget control.

_Notes:_ Two Boolean template controls implement three trained modes; this is not a conventional reasoning_effort string parameter. Prefix-level delivery is other because the efficient tag is a user-message suffix.

**Tool-call protocol:**

| | |
|---|---|
| Format | `xml-like` |
| Start token | `<tool_call>` |
| End token | `</tool_call>` |
| Arguments schema | Nested <function=NAME> and <parameter=NAME> blocks. |

### Advanced

**Self-distillation:** Distillation from Nemotron 3 Ultra Base plus post-training MOPD; teacher models are distinct, so this is not asserted to be same-model self-distillation.

**Mixed precision:** [Unknown/Not Disclosed]

## Multimodal

| | |
|---|---|
| Modalities | text, image, video |
| Fusion | `projection_mlp` |

**Fusion notes:** C-RADIO encoder and connector extend an initially text-only language backbone. No audio encoder is configured (sound_config=null).

### Vision encoder

| | |
|---|---|
| Architecture | C-RADIO ViT-Huge |
| Depth (layers) | 32 |
| Hidden size | 1280 |
| Intermediate size | [Unknown/Not Disclosed] |
| Num heads | 16 |
| Patch size | 16 |
| Input channels | 3 |
| Output dim → LM | [Unknown/Not Disclosed] |
| Spatial merge size | [Unknown/Not Disclosed] |
| Temporal patch size | [Unknown/Not Disclosed] |

### Vision token anchors (LM vocab IDs)

| | |
|---|---|
| image_token_id | 18 |
| video_token_id | [Unknown/Not Disclosed] |
| vision_start_token_id | [Unknown/Not Disclosed] |
| vision_end_token_id | [Unknown/Not Disclosed] |

## Open questions

- Card reports 67B SWE mid-training tokens, report states 65.4B; both source statements are retained.
- The collected sources do not establish the aggregate pretraining token budget or a single optimizer/LR schedule covering all stages.
- The 88-block count is not comparable to a standard transformer layer count without its 40/40/8 decomposition.
- No FP4-QAT adoption is attributed to this BF16 record based only on its separate NVFP4 sibling.

---

_Generated from `data/extracted/nemotron-3.5-super-vl-120b-a12b-bf16.json` by `python -m llm_tech_matrix.extraction.render`. Edit the JSON, not this file._
