# Qwen4-35B-A3B

> 中文版：[qwen4-35b-a3b.zh.md](./qwen4-35b-a3b.zh.md)

*Schema version: 8*

## Overview

| | |
|---|---|
| Family | Qwen |
| Released | 2026-12 |
| Openness | Open weights |
| Total parameters | 35B main model + 20B n-gram embeddings + 2B MTP (model-card accounting) |
| Active parameters | 3B (main model; model-card rounded figure) |

**Variant policy:** Apache-2.0 post-trained BF16 checkpoint; FP8 is a precision sibling, not another architecture. The pinned December revision includes the December 7 MTP update; the card says the main model weights were unchanged. Qwen4-Max is a separate hosted model. Counts for n-gram tables and MTP are retained separately rather than treating the 35B name as the complete checkpoint size.

## Sources

- <https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/LICENSE>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/chat_template.jinja>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/encoding_qwen4.py>
- <https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer_config.json>
- <https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B>

## Architecture

### Backbone

| | |
|---|---|
| Layers | 40 |
| Hidden dim | 2048 |
| Context window | 1048576 |

**Context notes:** Native 1,048,576 positions in the checkpoint, matching the card; no inherited 262K/YaRN limit from Qwen3.8-Flash-Next.

### Attention (hybrid)

| | |
|---|---|
| Variant | hybrid |
| Heads | 16 |
| KV heads | 2 |
| Head dim | 256 |

**RoPE:** type=`mrope`, base=`10000000`

RoPE scaling:

```json
{
  "mrope_interleaved": true,
  "mrope_section": [
    11,
    11,
    10
  ],
  "partial_rotary_factor": 0.25,
  "rope_theta": 10000000,
  "rope_type": "default"
}
```

**Hybrid attention variants:**

| Name | Family | Q heads | KV heads | Head dim | RoPE | Notes |
|---|---|---|---|---|---|---|
| `gated_deltanet` | `linear_attention` | 16 | 16 | 128 | — | 32 value heads of width 128; convolution width 4; sigmoid output gate; recurrent state dtype float32. |
| `qwen_sparse_attention` | `sparse_softmax_attention` | 16 | 2 | 256 | Partial mRoPE: 64 rotary dimensions of 256. | — |

**Layer pattern:** Ten repetitions of three Gated DeltaNet layers and one QSA layer: 30 linear + 10 sparse-attention layers.

**Sparse attention:**

| | |
|---|---|
| Kind | `qsa` |
| Selected entries (top-k) | 2048 |
| Indexer heads | 4 |
| Indexer head dim | 128 |
| KV compression ratio | 4 for indexer keys; core KV remains token-level. |

**Selection rule:** Block-level indexer; budget 512 four-token blocks / 2048 tokens, as disclosed by the model card.

**Training recipe:** [Unknown/Not Disclosed]

_Notes:_ Indexer has one shared key head. Training details of the larger architecture preview are not assumed to be this release's recipe.

### FFN (moe)

**MoE:**

| | |
|---|---|
| Routed experts | 256 |
| Active experts per token | 8 |
| Shared experts | 1 |
| Per-expert intermediate size | 512 |

**Routing:** Eight routed plus one shared expert; router_aux_loss_coef=0.001. Full routing/training algorithm is not disclosed in these checkpoint sources.

### Components

| | |
|---|---|
| Activation | SiLU/SwiGLU MoE; sigmoid DeltaNet output gate. |
| Normalization | RMSNorm, epsilon 1e-6. |

**Embedding notes:** Vocabulary 248320; untied input/output embeddings. Reference tiktoken implementation distinguishes control-token IDs; the compatibility Jinja template may produce different token IDs.

### Residual connections

| | |
|---|---|
| Kind | `gated-residual` |
| Expansion factor (n_hc) | 4 |
| Solver iterations | [Unknown/Not Disclosed] |
| Dynamic parameterization | `[Unknown/Not Disclosed]` |

_Notes:_ Gated Residual with bottleneck rank 256 (hc_count=4, hc_lowrank=256); solver/constraint details are not disclosed for this checkpoint.

### Auxiliary modules

**Qwen4 MTP head**

| | |
|---|---|
| Purpose | `multi_token_prediction` |
| Shipped in checkpoint | `True` |

**Architecture:** One full-attention layer (config.text_config.mtp); card reports 2B parameters and multi-step training.

_Notes:_ One module layer does not disclose the number of additional supervised prediction steps.

### Memory modules

**Per-layer n-gram embedding (PLE)**

| | |
|---|---|
| Kind | `ngram_embedding` |
| Parameters | 20B (rounded model-card figure) |
| Injected at layers | [2] |

**Addressing:** Bigram/trigram lookup; config ngram_size=3 and heads_per_ngram=8.

**Table configuration:** ngram_vocab_size_base=10000000; ple_embed_dim=2048; ple_conv_kernel_size=4; split_ngram_parts=128.

_Notes:_ Kept separate from the 35B main model. No storage/offload or optimizer recipe is inferred from the earlier preview.

### Parallelism / infra

[Unknown/Not Disclosed]

## Training

| | |
|---|---|
| Optimizer | [Unknown/Not Disclosed] |
| Total training tokens | [Unknown/Not Disclosed] |

**LR schedule:** [Unknown/Not Disclosed]

### Training objectives (beyond next-token prediction)

**Multi-Token Prediction (MTP):**

| | |
|---|---|
| Depth (D) | [Unknown/Not Disclosed] |
| Loss weight schedule | [Unknown/Not Disclosed] |

_Shared modules:_ mtp_use_dedicated_embeddings=false; multi-step MTP training is stated in the card.

### Alignment

**SFT:** [Unknown/Not Disclosed]

**RL method:** [Unknown/Not Disclosed]

**RLAIF:** `[Unknown/Not Disclosed]`

**Inference modes (runtime-switchable):**

| Name | Trigger | Description |
|---|---|---|
| `xhigh` | reasoning_effort=xhigh | Published xhigh inference setting. |
| `high` | reasoning_effort=high (default) | Published high inference setting. |
| `low` | reasoning_effort=low | Published low inference setting. |
| `off` | reasoning_effort=off | Published off inference setting. |

- **`xhigh`**
    - Kwargs: `reasoning_effort=xhigh`
    - Recommended sampling: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`
- **`high`**
    - Kwargs: `reasoning_effort=high`
    - Recommended sampling: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`
- **`low`**
    - Kwargs: `reasoning_effort=low`
    - Recommended sampling: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`
- **`off`**
    - Kwargs: `reasoning_effort=off`
    - Recommended sampling: `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`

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

**Unrecognized value:** Compatibility template rejects unsupported values and conflicting enable_thinking settings.

_Notes:_ preserve_thinking defaults on. enable_thinking=false is equivalent to off. Reference encoding and compatibility template share the effort labels; their tokenization differs.

**Tool-call protocol:**

| | |
|---|---|
| Format | `xml-like` |
| Start token | `<tool_call>` |
| End token | `</tool_call>` |
| Arguments schema | Nested <function=NAME> and <parameter=NAME> blocks in the released compatibility template. |

_Notes:_ Reference encoding is preferred by the card; the Jinja path is for ecosystem compatibility.

### Advanced

**Self-distillation:** [Unknown/Not Disclosed]

**Mixed precision:** [Unknown/Not Disclosed]

## Multimodal

| | |
|---|---|
| Modalities | text, image, video |
| Fusion | `native_early` |

**Fusion notes:** Language decoder and vision encoder ship together; native image/video understanding.

### Vision encoder

| | |
|---|---|
| Architecture | Qwen4 vision transformer |
| Depth (layers) | 27 |
| Hidden size | 1152 |
| Intermediate size | 4304 |
| Num heads | 16 |
| Patch size | 16 |
| Input channels | 3 |
| Output dim → LM | 2048 |
| Spatial merge size | 2 |
| Temporal patch size | 2 |

### Vision token anchors (LM vocab IDs)

| | |
|---|---|
| image_token_id | 248056 |
| video_token_id | 248057 |
| vision_start_token_id | 248053 |
| vision_end_token_id | 248054 |

## Open questions

- The checkpoint card does not disclose optimizer, learning-rate schedule, corpus token budget, data proportions, or detailed post-training stages. Do not inherit the Flash-Next preview recipe.
- MTP prediction depth/loss and n-gram optimizer/storage placement remain undisclosed.
- The card rounds main/active/n-gram/MTP counts; preserve its accounting rather than substituting a derived precise total.

---

_Generated from `data/extracted/qwen4-35b-a3b.json` by `python -m llm_tech_matrix.extraction.render`. Edit the JSON, not this file._
