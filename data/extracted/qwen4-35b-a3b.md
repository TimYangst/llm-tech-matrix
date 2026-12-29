# Qwen4-35B-A3B

> 中文版：[qwen4-35b-a3b.zh.md](./qwen4-35b-a3b.zh.md)

*Schema version: 10*

## Overview

| | |
|---|---|
| Family | Qwen |
| Released | 2026-12 |
| Openness | Open weights |
| Total parameters | 35B (LM) + 20B n-gram embeddings + 2B MTP |
| Active parameters | 3B (LM) |

**Variant policy:** Public weights inspected at c93e56b88723044caa5fb44d752795e41f7a0cc8; repository-creation month is used when no release date is stated in the model card. Apache-2.0 open multimodal checkpoint; Qwen4-Max is a separately hosted product. December 7 changes the MTP module while leaving main weights unchanged (card).

## Sources

- <https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer_config.json>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/processor_config.json>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/generation_config.json>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/LICENSE>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/README-tokenizer.md>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/encoding_qwen4.py>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/chat_template.jinja>
- <https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B>

## Architecture

### Backbone

| | |
|---|---|
| Layers | 40 |
| Hidden dim | 2048 |
| Context window | 1048576 |

### Attention (hybrid)

| | |
|---|---|
| Variant | hybrid |
| Heads | 16 |
| KV heads | 2 |
| Head dim | 256 |

**RoPE:** type=`mrope`, base=`10000000`

**Hybrid attention variants:**

| Name | Family | Q heads | KV heads | Head dim | RoPE | Notes |
|---|---|---|---|---|---|---|
| `gated_deltanet` | `linear_attention` | 16 | 16 | 128 | — | 32 value heads; conv kernel 4. |
| `qwen_sparse_attention` | `gqa` | 16 | 2 | 256 | — | 64 rotary dimensions; output gate sigmoid. |

**Layer pattern:** (3 Gated DeltaNet + 1 Qwen Sparse Attention) × 10.

**Sparse attention:**

| | |
|---|---|
| Kind | `qsa` |
| Selected entries (top-k) | 2048 |
| Indexer heads | 4 |
| Indexer head dim | 128 |
| KV compression ratio | 4 (indexer key pooling) |

**Selection rule:** 512 micro-blocks / 2048 tokens; indexer has 4 Q heads and 1 shared K head.

_Notes:_ indexer_budget=2048; indexer_compress_ratio=4.

### FFN (moe)

**MoE:**

| | |
|---|---|
| Routed experts | 256 |
| Active experts per token | 8 |
| Shared experts | 1 |
| Per-expert intermediate size | 512 |

**Routing:** Config: router_aux_loss_coef=0.001

### Components

| | |
|---|---|
| Activation | SwiGLU (silu config; MoE) |
| Normalization | RMSNorm (`rms_norm_eps=1e-06`) |

**Embedding notes:** vocab_size=248320; tie_word_embeddings=False.

### Residual connections

| | |
|---|---|
| Kind | `gated-residual` |
| Expansion factor (n_hc) | 4 |
| Solver iterations | [Unknown/Not Disclosed] |
| Dynamic parameterization | `[Unknown/Not Disclosed]` |

**Constraint:** [Unknown/Not Disclosed]

_Notes:_ hc_count=4, hc_lowrank=256; the card names Gated Residual.

### Auxiliary modules

**MTP module**

| | |
|---|---|
| Purpose | `multi_token_prediction` |
| Shipped in checkpoint | `True` |

**Architecture:** 1 layer; 2B parameters; multi-step training.

_Notes:_ Updated December 7 without changing main model weights.

### Memory modules

**N-gram embedding**

| | |
|---|---|
| Kind | `ngram_embedding` |
| Parameters | 20B |
| Injected at layers | [2] |

**Addressing:** Bigrams/trigrams (card); heads_per_ngram=8, ngram_size=3.

**Table configuration:** ngram_vocab_size_base=10000000; ple_embed_dim=2048; split_ngram_parts=128; conv kernel=4.

_Notes:_ Parameter accounting is separate from the 35B LM and 2B MTP. The card states no extra accelerator-memory overhead but does not disclose the exact storage implementation.

### Parallelism / infra

[Unknown/Not Disclosed]

## Training

| | |
|---|---|
| Optimizer | [Unknown/Not Disclosed] |
| Total training tokens | [Unknown/Not Disclosed] |

**LR schedule:** [Unknown/Not Disclosed]

**Data mix notes:** [Unknown/Not Disclosed]

### Training objectives (beyond next-token prediction)

**Multi-Token Prediction (MTP):**

| | |
|---|---|
| Depth (D) | [Unknown/Not Disclosed] |
| Loss weight schedule | [Unknown/Not Disclosed] |

_Shared modules:_ mtp_use_dedicated_embeddings=false

### Alignment

**SFT:** [Unknown/Not Disclosed]

**RL method:** [Unknown/Not Disclosed]

**RLAIF:** `[Unknown/Not Disclosed]`

**Inference modes (runtime-switchable):**

| Name | Trigger | Description |
|---|---|---|
| `reasoning_effort=xhigh` | Pass reasoning_effort="xhigh". | Reasoning level xhigh. |
| `reasoning_effort=high` | Default. | Reasoning level high. |
| `reasoning_effort=low` | Pass reasoning_effort="low". | Reasoning level low. |
| `reasoning_effort=off` | Pass reasoning_effort="off". | Off disables thinking. |
| `preserved thinking` | preserve_thinking defaults to enabled (card). | Retains reasoning across turns. |

- **`reasoning_effort=xhigh`**
    - Kwargs: `reasoning_effort=xhigh`
- **`reasoning_effort=high`**
    - Kwargs: `reasoning_effort=high`
- **`reasoning_effort=low`**
    - Kwargs: `reasoning_effort=low`
- **`reasoning_effort=off`**
    - Kwargs: `reasoning_effort=off`
- **`preserved thinking`**
    - Kwargs: `preserve_thinking=true`

**Reasoning effort:**

| | |
|---|---|
| API parameter | `reasoning_effort` |
| Delivery | `system_message_instruction` |
| Scale | `discrete` |

| Level | Numeric value | Default | Rendering | Notes |
|---|---|---|---|---|
| `xhigh` | — |  | Reasoning effort is set to xhigh. | — |
| `high` | — | ✓ | Reasoning effort is set to high. | — |
| `low` | — |  | Reasoning effort is set to low. | — |
| `off` | — |  | Reasoning effort is set to off. | — |

**Unrecognized value:** The reference encoder raises ValueError for unsupported values and conflicting enable_thinking/reasoning_effort settings.

### Advanced

**Self-distillation:** [Unknown/Not Disclosed]

**Mixed precision:** [Unknown/Not Disclosed]

## Multimodal

| | |
|---|---|
| Modalities | text, image, video |
| Fusion | `native_early` |

**Fusion notes:** Vision encoder and language backbone are shipped together in the conditional-generation checkpoint; projector shape comes from the config.

### Vision encoder

| | |
|---|---|
| Architecture | qwen4_moe_vision |
| Depth (layers) | 27 |
| Hidden size | 1152 |
| Intermediate size | 4304 |
| Num heads | 16 |
| Patch size | 16 |
| Input channels | 3 |
| Output dim → LM | 2048 |
| Spatial merge size | 2 |
| Temporal patch size | 2 |

_Notes:_ Config:

### Vision token anchors (LM vocab IDs)

| | |
|---|---|
| image_token_id | 248056 |
| video_token_id | 248057 |
| vision_start_token_id | 248053 |
| vision_end_token_id | 248054 |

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
| Recipe IDs | native-mtp |

- [Model Overview / MTP](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md): Number of Parameters: 35B with 3B activated, plus 20B n-gram embedding and 2B MTP

**native-mtp:** Shipped Qwen4 MTP module

| | |
|---|---|
| Engine algorithm | [Unknown/Not Disclosed] |
| Draft tokens | [Unknown/Not Disclosed] |
| Token-count parameter | [Unknown/Not Disclosed] |
| Recipe default enabled | [Unknown/Not Disclosed] |
| Engine | [Unknown/Not Disclosed] |
| Conditions | — |

## Inference execution

Assessment: documented

Only source-documented inference guidance is asserted.

### Shipped Qwen4 MTP module (`native-mtp`)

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

Card: one physical MTP layer trained with multiple steps; updated December 7 without changing main weights. No activation algorithm/default is inferred from the module.

**Evidence:**

- [Model Overview / MTP](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md): Number of Parameters: 35B with 3B activated, plus 20B n-gram embedding and 2B MTP

## Open questions

- The release-specific pretraining token count, learning-rate schedule and full post-training recipe are not disclosed in the registered sources.
- The tokenizer reference distinguishes control-token IDs from ordinary text. The compatibility Jinja template can yield different IDs for the same formatted text; the reference encoder takes precedence.

---

_Generated from `data/extracted/qwen4-35b-a3b.json` by `python -m llm_tech_matrix.extraction.render`. Edit the JSON, not this file._
