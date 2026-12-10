# Molmo3-8B

> 中文版：[molmo3-8b.zh.md](./molmo3-8b.zh.md)

*Schema version: 8*

## Overview

| | |
|---|---|
| Family | Molmo |
| Released | 2026-12 |
| Openness | Open weights |
| Total parameters | 8B-class language backbone; exact combined model total undisclosed |
| Active parameters | [Unknown/Not Disclosed] |

**Variant policy:** Apache-2.0 8B checkpoint, separate from Molmo3-4B. Initialized from Qwen3-8B and SigLIP 2 so400m; these pretrained components do not make this a Qwen thinking/agentic checkpoint. Card notes academic/non-commercial third-party training datasets and asks users to review data terms.

## Sources

- <https://huggingface.co/allenai/Molmo3-8B/resolve/b00d957bc9516a4483c7ee83d63718c25a53c108/config.json>
- <https://huggingface.co/allenai/Molmo3-8B/resolve/b00d957bc9516a4483c7ee83d63718c25a53c108/README.md>
- <https://huggingface.co/allenai/Molmo3-8B/resolve/b00d957bc9516a4483c7ee83d63718c25a53c108/chat_template.jinja>
- <https://huggingface.co/allenai/Molmo3-8B/resolve/b00d957bc9516a4483c7ee83d63718c25a53c108/configuration_molmo3.py>
- <https://huggingface.co/allenai/Molmo3-8B/resolve/b00d957bc9516a4483c7ee83d63718c25a53c108/modeling_molmo3.py>
- <https://huggingface.co/api/models/allenai/Molmo3-8B>
- <https://allenai.org/blog/molmo3>

## Architecture

### Backbone

| | |
|---|---|
| Layers | 36 |
| Hidden dim | 4096 |
| Context window | 16384 |

### Attention (gqa)

| | |
|---|---|
| Variant | gqa |
| Heads | 32 |
| KV heads | 8 |
| Head dim | 128 |

**RoPE:** type=`standard`, base=`1000000`

**Attention notes:** Qwen3-style QK norm. Same-image/frame vision tokens attend bidirectionally; the decoder is otherwise causal. This is not a switchable reasoning-effort model.

### FFN (dense)

**Dense intermediate size:** `12288`

### Components

| | |
|---|---|
| Activation | SiLU language MLP; GELU vision MLP. |
| Normalization | Language RMSNorm epsilon 1e-6, QK norm type qwen3; vision layer_norm_eps=1e-6. |

**Embedding notes:** 151936 original input-embedding rows frozen during training; 128 added rows trained, total vocabulary 152064; untied embeddings.

### Auxiliary modules

**Pointing and segmentation heads**

| | |
|---|---|
| Purpose | `other` |
| Shipped in checkpoint | `True` |

**Architecture:** Attention-based coarse-to-fine patch/subpatch/location pointing, plus a native mask head with two-step learned diffusion refinement.

_Notes:_ Grounding outputs accompany token output; these are dedicated heads, not image generation by the language decoder.

### Parallelism / infra

[Unknown/Not Disclosed]

## Training

| | |
|---|---|
| Optimizer | [Unknown/Not Disclosed] |
| Total training tokens | [Unknown/Not Disclosed] |

**LR schedule:** [Unknown/Not Disclosed]

**Data mix notes:** Two-stage training: image-only then image/multi-image/video, using public data, PixMo/Molmo2/MolmoPoint/WildDet3D and 11 newly constructed datasets. The card says new datasets will be released; do not claim all data is already downloadable.

### Training objectives (beyond next-token prediction)

**Other objectives:**

- Next-token prediction with cross-entropy pointing supervision and focal/Dice mask losses (weights 20 and 5).

### Alignment

**SFT:** Supervised multimodal/grounding training of pretrained language and vision components; all parameters trainable except original input-vocabulary rows.

**RL method:** [Unknown/Not Disclosed]

**RLAIF:** `[Unknown/Not Disclosed]`

### Advanced

**Self-distillation:** [Unknown/Not Disclosed]

**Mixed precision:** [Unknown/Not Disclosed]

## Multimodal

| | |
|---|---|
| Modalities | text, image, video |
| Fusion | `projection_mlp` |

**Fusion notes:** Attention pooling of 2x2 image / 3x3 video patch windows, then MLP projection into the LM; optional depth-map features are added.

### Vision encoder

| | |
|---|---|
| Architecture | SigLIP 2 so400m initialized ViT |
| Depth (layers) | 25 |
| Hidden size | 1152 |
| Intermediate size | 4304 |
| Num heads | 16 |
| Patch size | 14 |
| Input channels | 3 |
| Output dim → LM | [Unknown/Not Disclosed] |
| Spatial merge size | [Unknown/Not Disclosed] |
| Temporal patch size | [Unknown/Not Disclosed] |

### Vision token anchors (LM vocab IDs)

| | |
|---|---|
| image_token_id | [Unknown/Not Disclosed] |
| video_token_id | [Unknown/Not Disclosed] |
| vision_start_token_id | 151936 |
| vision_end_token_id | 151937 |

## Open questions

- Exact combined parameter count is not disclosed; 8B denotes the language-backbone class and must not be treated as all module parameters.
- Weights are FP32 (card and config) while examples request BF16 compute; training precision is not inferred from either.
- Config adapter vision_feature_layer=[24,18] differs from the card prose describing third-/ninth-to-last ViT layers; preserve the discrepancy for implementation review.
- Optimizer, token budget and LR schedule remain unknown; the card says long-context training was skipped.

---

_Generated from `data/extracted/molmo3-8b.json` by `python -m llm_tech_matrix.extraction.render`. Edit the JSON, not this file._
