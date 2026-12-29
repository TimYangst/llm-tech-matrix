# NemoChonk-Flash-422B-A24B-Preview

> 中文版：[nemochonk-flash-422b-a24b-preview.zh.md](./nemochonk-flash-422b-a24b-preview.zh.md)

*Schema version: 10*

## Overview

| | |
|---|---|
| Family | Mistral |
| Released | 2026-12 |
| Openness | Open weights |
| Total parameters | 422.1B |
| Active parameters | 24.1B |

**Variant policy:** Public weights inspected at 5941d164b2d55751022d52304750b9878eafac29; repository-creation month is used when no release date is stated in the model card. Official product name is Mistral 5 Flash Preview; HF name is NemoChonk. Jointly pretrained with NVIDIA through the Nemotron Coalition. Mistral 5 Ecosystem Open-Weight License requires an agreement for Model-as-a-Service business or organizations above USD 1B annual revenue.

## Sources

- <https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/raw/5941d164b2d55751022d52304750b9878eafac29/README.md>
- <https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/raw/5941d164b2d55751022d52304750b9878eafac29/params.json>
- <https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/raw/5941d164b2d55751022d52304750b9878eafac29/LICENSE.md>
- <https://huggingface.co/api/models/mistralai/NemoChonk-Flash-422B-A24B-Preview>

## Architecture

### Backbone

| | |
|---|---|
| Layers | 92 |
| Hidden dim | 5632 |
| Context window | 1048576 |

### Attention (hybrid)

| | |
|---|---|
| Variant | hybrid |
| Heads | 32 |
| KV heads | 1 |
| Head dim | 256 |

**RoPE:** type=`none`, base=`[Unknown/Not Disclosed]`

**Hybrid attention variants:**

| Name | Family | Q heads | KV heads | Head dim | RoPE | Notes |
|---|---|---|---|---|---|---|
| `gdp` | `linear_attention` | 40 | 40 | 128 | — | GDP: 40 V heads × 64; num_householder=3; conv kernel=4; Mamba2-style output gate. |
| `sparse_mqa` | `mqa` | 32 | 1 | 256 | NoPE | Sparse MQA, not MLA; kv_lora_rank and q_lora_rank are null. |

**Layer pattern:** Raw Megatron sublayer pattern: M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-

**Sparse attention:**

| | |
|---|---|
| Kind | `dsa` |
| Selected entries (top-k) | 2048 |
| Indexer heads | 8 |
| Indexer head dim | 128 |

**Selection rule:** Sparse-MQA indexer, top-2048; full DSA layers selected by the params sharing string.

_Notes:_ fp8_indexer=true and fp8_kv_cache=true; sharing string retained in task notes, without inventing source/consumer-layer mappings.

### FFN (moe)

**MoE:**

| | |
|---|---|
| Routed experts | 512 |
| Active experts per token | 10 |
| Shared experts | 1 |
| Per-expert intermediate size | 7168 |
| Routed-expert latent dim | 1536 |

**Routing:** Config: renorm_strategy=NORMALIZED_SIGMOID, use_load_balancing_bias=True, router_bias_space=logit

### Components

| | |
|---|---|
| Activation | Squared ReLU, tanh clamp scale 16 |
| Normalization | [Unknown/Not Disclosed] |

**Embedding notes:** vocab_size=262144; tie_word_embeddings=False.

### Residual connections

| | |
|---|---|
| Kind | `wide-residual` |
| Expansion factor (n_hc) | 3 |
| Solver iterations | [Unknown/Not Disclosed] |
| Dynamic parameterization | `[Unknown/Not Disclosed]` |

**Constraint:** [Unknown/Not Disclosed]

_Notes:_ num_residuals=3; write_init_scale=0.01; retention init=0.999, max_forget=0.1. No Sinkhorn/mHC claim is made.

### Auxiliary modules

**MTP speculative decoder**

| | |
|---|---|
| Purpose | `multi_token_prediction` |
| Shipped in checkpoint | `True` |

**Architecture:** 1 layer, depth=3 (params); 3-token speculative decoding (card).

### Parallelism / infra

[Unknown/Not Disclosed]

## Training

| | |
|---|---|
| Optimizer | Muon; AdamW for GDP router (card Model Provenance). |
| Total training tokens | [Unknown/Not Disclosed] |

**LR schedule:** [Unknown/Not Disclosed]

**Data mix notes:** From scratch; two-phase 70/30 data curriculum.

### Training objectives (beyond next-token prediction)

**Multi-Token Prediction (MTP):**

| | |
|---|---|
| Depth (D) | 3 |
| Loss weight schedule | [Unknown/Not Disclosed] |

_Shared modules:_ [Unknown/Not Disclosed]

### Alignment

**SFT:** [Unknown/Not Disclosed]

**RL method:** [Unknown/Not Disclosed]

**RLAIF:** `[Unknown/Not Disclosed]`

**Inference modes (runtime-switchable):**

| Name | Trigger | Description |
|---|---|---|
| `reasoning_effort=low` | Pass reasoning_effort='low'. | Reasoning level low. |
| `reasoning_effort=high` | Default (card). | Reasoning level high. |
| `reasoning_effort=max` | Pass reasoning_effort='max'. | Reasoning level max. |

- **`reasoning_effort=low`**
    - Kwargs: `reasoning_effort=low`
- **`reasoning_effort=high`**
    - Kwargs: `reasoning_effort=high`
- **`reasoning_effort=max`**
    - Kwargs: `reasoning_effort=max`

**Reasoning effort:**

| | |
|---|---|
| API parameter | `reasoning_effort` |
| Delivery | `other` |
| Scale | `discrete` |

| Level | Numeric value | Default | Rendering | Notes |
|---|---|---|---|---|
| `low` | — |  | [Unknown/Not Disclosed] | — |
| `high` | — | ✓ | [Unknown/Not Disclosed] | — |
| `max` | — |  | [Unknown/Not Disclosed] | — |

**Applies when:** Per-request levels; set explicitly as recommended by the card.

### Advanced

**Self-distillation:** [Unknown/Not Disclosed]

**Mixed precision:** MXFP8 pretraining (card); routed experts packaged in MXFP4.

### Quantization (shipped weights)

| | |
|---|---|
| Weight format | `mxfp4` |
| Activation format | `[Unknown/Not Disclosed]` |
| Method | `qat` |

**Scope:** Routed experts: experts_fake_quant=mxfp4 and PackMxfp4RoutedExperts=true (params).

_Notes:_ Attention/indexer uses FP8 flags; Nano also specifies 1×32 MXFP8 projection blocks. Method QAT is supported by experts_fake_quant; exact training-stage placement remains undisclosed.

## Multimodal

| | |
|---|---|
| Modalities | text, image |
| Fusion | `native_early` |

**Fusion notes:** Vision encoder and patch_merge projector shipped in params; native image/text model (card).

### Vision encoder

| | |
|---|---|
| Architecture | Pixtral-style vision encoder; exact training origin not disclosed in these preview sources. |
| Depth (layers) | 30 |
| Hidden size | 2048 |
| Intermediate size | 6144 |
| Num heads | 16 |
| Patch size | 14 |
| Input channels | 3 |
| Output dim → LM | [Unknown/Not Disclosed] |
| Spatial merge size | 2 |
| Temporal patch size | [Unknown/Not Disclosed] |

_Notes:_ Config: image_size=1540, mm_projector_id=patch_merge

### Vision token anchors (LM vocab IDs)

| | |
|---|---|
| image_token_id | 10 |
| video_token_id | [Unknown/Not Disclosed] |
| vision_start_token_id | [Unknown/Not Disclosed] |
| vision_end_token_id | 13 |

## Speculative decoding: official guidance

| | |
|---|---|
| Assessment | documented |
| Model-wide default enabled | [Unknown/Not Disclosed] |

Native draft design, framework algorithm name, physical module count, drafted-token count and recipe default are separate fields. No model-wide default-on behavior is inferred; hardware/workload-specific recipes can enable or disable speculation.

### mtp

| | |
|---|---|
| Draft weights | in_checkpoint |
| Draft model | [Unknown/Not Disclosed] |
| Recipe IDs | mtp-vllm-fork |

- [Serve the model](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/raw/5941d164b2d55751022d52304750b9878eafac29/README.md): Both checkpoints include 3-token MTP speculative decoding.

**mtp-vllm-fork:** Mistral-maintained vLLM MTP recipe

| | |
|---|---|
| Engine algorithm | mtp |
| Draft tokens | 3 |
| Token-count parameter | --speculative-config:num_speculative_tokens |
| Recipe default enabled | [Unknown/Not Disclosed] |
| Engine | vllm |
| Conditions | — |

| | |
|---|---|
| --speculative-config | {"method": "mtp", "num_speculative_tokens": 3} |

## Inference execution

Assessment: documented

Only source-documented inference guidance is asserted.

### Mistral-maintained vLLM MTP recipe (`mtp-vllm-fork`)

| | |
|---|---|
| Kind | speculative_decoding |
| Phases | speculative_decode |
| Physical layers | — |
| Cycle | — |
| Operations | speculative_draft, target_verification |
| Query rows | — |
| Approximation | [Unknown/Not Disclosed] |
| Training adaptation | [Unknown/Not Disclosed] |
| Provenance scope | engine |
| Implementation status | reported_only |

Engine: vllm; hardware: [Unknown/Not Disclosed]

| | |
|---|---|
| --speculative-config | {"method": "mtp", "num_speculative_tokens": 3} |

Requires the Mistral-maintained Mistral5-NemoChonk-Preview fork in the card; this is not a current general-upstream support claim.

**Evidence:**

- [Serve the model](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/raw/5941d164b2d55751022d52304750b9878eafac29/README.md): Both checkpoints include 3-token MTP speculative decoding.

## Open questions

- The release-specific pretraining token count, learning-rate schedule and full post-training recipe are not disclosed in the registered sources.
- The GDP linear-attention name and Householder count are disclosed, but its mathematical update is not specified by params.json alone.
- The wide-residual configuration is not sufficient to classify it as mHC or Qwen Gated Residual. It remains a separate named entry.
- params.n_layers counts Megatron sublayers; the hybrid pattern is retained verbatim. No Transformer-block count is inferred.
- No authoritative prompt template is shipped in these Mistral-format repositories; exact effort control tokens remain UNKNOWN; the card states high as default.

---

_Generated from `data/extracted/nemochonk-flash-422b-a24b-preview.json` by `python -m llm_tech_matrix.extraction.render`. Edit the JSON, not this file._
