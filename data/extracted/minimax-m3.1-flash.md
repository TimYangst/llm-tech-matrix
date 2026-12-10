# MiniMax-M3.1-Flash

> 中文版：[minimax-m3.1-flash.zh.md](./minimax-m3.1-flash.zh.md)

*Schema version: 8*

## Overview

| | |
|---|---|
| Family | MiniMax |
| Released | 2026-10 |
| Openness | Open weights |
| Total parameters | Approximately 428B |
| Active parameters | 23B |

**Variant policy:** Official October 19 model launch; weights were promised later in that announcement and are now present in the pinned official repository. Date records model launch, not a verified first-public-weight date. Custom MiniMax community license. The checkpoint packages mixed-precision main weights and a separate dspark/ draft; hosted aliases are not additional records.

## Sources

- <https://www.minimax.io/blog/minimax-m31f>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/resolve/ce7f4df87d2e05262f5775f373dac4772f134041/config.json>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/resolve/ce7f4df87d2e05262f5775f373dac4772f134041/README.md>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/resolve/ce7f4df87d2e05262f5775f373dac4772f134041/LICENSE>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/resolve/ce7f4df87d2e05262f5775f373dac4772f134041/chat_template.jinja>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/resolve/ce7f4df87d2e05262f5775f373dac4772f134041/configuration_minimax_m3_vl.py>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/resolve/ce7f4df87d2e05262f5775f373dac4772f134041/dspark/config.json>
- <https://huggingface.co/api/models/MiniMaxAI/MiniMax-M3.1-Flash>

## Architecture

### Backbone

| | |
|---|---|
| Layers | 60 |
| Hidden dim | 6144 |
| Context window | 1048576 |

### Attention (gqa)

| | |
|---|---|
| Variant | gqa |
| Heads | 64 |
| KV heads | 4 |
| Head dim | 128 |

**RoPE:** type=`standard`, base=`10000000`

RoPE scaling:

```json
{
  "partial_rotary_factor": 0.5,
  "rotary_dim": 64
}
```

**Attention notes:** Per-head QK normalization; attention_output_gate=false. All 60 sparse_attention_freq entries are enabled.

**Sparse attention:**

| | |
|---|---|
| Kind | `msa` |
| Selected entries (top-k) | 16 blocks x 128 tokens; sparse_local_block=1 (inclusion in top-k not established) |
| Indexer heads | 4 |
| Indexer head dim | 128 |

**Selection rule:** MSA at every layer; max-scored block selection with sparse_topk_blocks=16 and sparse_block_size=128; sparse_local_block=1.

**Training recipe:** [Unknown/Not Disclosed]

_Notes:_ Config sparse_topk_blocks is a block count, not a token-top-k parameter. The unit-bearing string preserves the schema's selected-entry meaning; sparse_disable_index_value is enabled throughout.

### FFN (hybrid)

**Dense intermediate size:** `12288`

**MoE:**

| | |
|---|---|
| Routed experts | 128 |
| Active experts per token | 4 |
| Shared experts | 1 |
| Per-expert intermediate size | 3072 |

**Routing:** Sigmoid scores with routing bias; routed_scaling_factor=2.0.

**Layer partition:** First three layers dense, remaining 57 MoE; attention sparsity also applies to the first three dense-FFN layers.

### Components

| | |
|---|---|
| Activation | swigluoai with alpha=1.702 and limit=7.0. |
| Normalization | RMSNorm epsilon 1e-6, use_gemma_norm=true; per-head QK norm. |

**Embedding notes:** Vocabulary 200064; untied embeddings.

### Auxiliary modules

**DSpark draft**

| | |
|---|---|
| Purpose | `speculative_decoding` |
| Shipped in checkpoint | `True` |

**Architecture:** Separate dspark/ config: 5 dense-FFN layers, width 6144, dense FFN 12288; block size 7, rank-256 Markov head; target layer IDs [3,17,31,45,59].

_Notes:_ Replaces M3's earlier EAGLE-like MTP approach. Not five extra main-backbone layers.

### Parallelism / infra

[Unknown/Not Disclosed]

## Training

| | |
|---|---|
| Optimizer | [Unknown/Not Disclosed] |
| Total training tokens | [Unknown/Not Disclosed] |

**LR schedule:** [Unknown/Not Disclosed]

### Alignment

**SFT:** [Unknown/Not Disclosed]

**RL method:** [Unknown/Not Disclosed]

**RLAIF:** `[Unknown/Not Disclosed]`

**Inference modes (runtime-switchable):**

| Name | Trigger | Description |
|---|---|---|
| `low` | reasoning_effort=low | Published low inference setting. |
| `medium` | reasoning_effort=medium | Published medium inference setting. |
| `high` | reasoning_effort=high | Published high inference setting. |
| `xhigh` | reasoning_effort=xhigh | Published xhigh inference setting. |
| `max` | reasoning_effort=max | Published max inference setting. |

- **`low`**
    - Kwargs: `reasoning_effort=low`
    - Recommended sampling: `temperature=1.0`, `top_p=0.95`
- **`medium`**
    - Kwargs: `reasoning_effort=medium`
    - Recommended sampling: `temperature=1.0`, `top_p=0.95`
- **`high`**
    - Kwargs: `reasoning_effort=high`
    - Recommended sampling: `temperature=1.0`, `top_p=0.95`
- **`xhigh`**
    - Kwargs: `reasoning_effort=xhigh`
    - Recommended sampling: `temperature=1.0`, `top_p=0.95`
- **`max`**
    - Kwargs: `reasoning_effort=max`
    - Recommended sampling: `temperature=1.0`, `top_p=0.95`

**Reasoning effort:**

| | |
|---|---|
| API parameter | `reasoning_effort` |
| Delivery | `prompt_prefix` |
| Scale | `discrete` |

| Level | Numeric value | Default | Rendering | Notes |
|---|---|---|---|---|
| `low` | — |  | <effort>low</effort> | — |
| `medium` | — |  | <effort>medium</effort> | — |
| `high` | — |  | <effort>high</effort> | — |
| `xhigh` | — |  | <effort>xhigh</effort> | — |
| `max` | — |  | <effort>max</effort> | — |

**Unrecognized value:** The Jinja template directly renders arbitrary supplied values; no membership check is present.

_Notes:_ Adaptive thinking instructions are always included. No default effort is disclosed; the effort tag is omitted when neither reasoning_effort nor effort is provided.

**Tool-call protocol:**

| | |
|---|---|
| Format | `xml-like` |
| Start token | `]<]minimax[>[<tool_call>` |
| End token | `]<]minimax[>[</tool_call>` |
| Arguments schema | Recursive XML element rendering for arguments, with MiniMax namespace prefixes. Null mapping values are omitted. |

### Advanced

**Self-distillation:** [Unknown/Not Disclosed]

**Mixed precision:** [Unknown/Not Disclosed]

### Quantization (shipped weights)

| | |
|---|---|
| Weight format | `nvfp4+mxfp8` |
| Activation format | `Dynamic MXFP8 on attention paths; MoE activation details undisclosed.` |
| Method | `qat` |
| Granularity | Attention weight_block_size=[1,32]; MoE group_size=16, nvfp4-pack-quantized. |

**Scope:** Routed MoE experts use NVFP4 (moe_quant_algo=NVFP4); attention paths use MXFP8. Routers, vision, projectors and embeddings appear in ignored_layers.

_Notes:_ The bfloat16 top-level dtype is not a description of every stored weight. Exact deployment kernels are not independently evaluated.

## Multimodal

| | |
|---|---|
| Modalities | text, image, video |
| Fusion | `native_early` |

**Fusion notes:** Dynamic-resolution image processing; patch merge 2x2 with temporal patch size 2.

### Vision encoder

| | |
|---|---|
| Architecture | MiniMax vision transformer |
| Depth (layers) | 32 |
| Hidden size | 1280 |
| Intermediate size | 5120 |
| Num heads | 16 |
| Patch size | 14 |
| Input channels | 3 |
| Output dim → LM | 6144 |
| Spatial merge size | [Unknown/Not Disclosed] |
| Temporal patch size | [Unknown/Not Disclosed] |

### Vision token anchors (LM vocab IDs)

| | |
|---|---|
| image_token_id | 200025 |
| video_token_id | 200026 |
| vision_start_token_id | [Unknown/Not Disclosed] |
| vision_end_token_id | [Unknown/Not Disclosed] |

## Open questions

- The first public weight-availability date is not established by the collected evidence; October refers to the launch announcement.
- Optimizer, training-token budget, data proportions, RL method and effort-training recipe remain undisclosed for this checkpoint.
- MSA specifies 16 blocks of 128 tokens and sparse_local_block=1. Whether the local block is included in the top-k budget requires a pinned implementation; no extra seventeenth block is asserted.

---

_Generated from `data/extracted/minimax-m3.1-flash.json` by `python -m llm_tech_matrix.extraction.render`. Edit the JSON, not this file._
