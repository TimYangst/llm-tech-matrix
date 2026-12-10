# Kimi K3.1 Pro

> 中文版：[kimi-k3.1-pro.zh.md](./kimi-k3.1-pro.zh.md)

*Schema version: 8*

## Overview

| | |
|---|---|
| Family | Kimi |
| Released | 2026-11 |
| Openness | Open weights |
| Total parameters | 2.8T |
| Active parameters | 104B |

**Variant policy:** Open Kimi-K3.1-Pro checkpoint under its custom Kimi K3.1 Pro license. Highspeed is a hosted offering; no separate Highspeed weights are established by these sources. Post-trained from Kimi K3, with a documented attention change: 24 Gated MLA layers become Gated DSA. API launch promises weights by November 4; the current official repository includes weight shards.

## Sources

- <https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/config.json>
- <https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/README.md>
- <https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/LICENSE>
- <https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/encoding_k3.py>
- <https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/configuration_kimi_k3.py>
- <https://huggingface.co/api/models/moonshotai/Kimi-K3.1-Pro>
- <https://www.kimi.ai/blog/kimi-k3-1-pro>

## Architecture

### Backbone

| | |
|---|---|
| Layers | 93 |
| Hidden dim | 7168 |
| Context window | 1048576 |

### Attention (hybrid)

| | |
|---|---|
| Variant | hybrid |
| Heads | 96 |
| KV heads | [Unknown/Not Disclosed] |
| Head dim | [Unknown/Not Disclosed] |

**RoPE:** type=`none`, base=`[Unknown/Not Disclosed]`

**MLA-specific:**

| | |
|---|---|
| kv_lora_rank | 512 |
| q_lora_rank | 1536 |
| qk_nope_head_dim | 128 |
| qk_rope_head_dim | 64 |
| v_head_dim | 128 |

**Hybrid attention variants:**

| Name | Family | Q heads | KV heads | Head dim | RoPE | Notes |
|---|---|---|---|---|---|---|
| `kda` | `linear_attention` | 96 | [Unknown/Not Disclosed] | 128 | — | 69 KDA layers; short_conv_kernel_size=4, gate_lower_bound=-5, full-rank gate. |
| `gated_mla` | `mla` | 96 | [Unknown/Not Disclosed] | [Unknown/Not Disclosed] | — | 24 Gated DSA layers: latent attention plus sparse indexer; mla_use_nope=true, mla_use_output_gate=true. |

**Layer pattern:** One-based config: KDA at layers 1-3, then a Gated DSA layer every fourth layer through 92, plus final layer 93. Total 69 KDA + 24 Gated DSA.

**Sparse attention:**

| | |
|---|---|
| Kind | `dsa` |
| Selected entries (top-k) | 2048 |
| Indexer heads | 32 |
| Indexer head dim | 128 |

**Selection rule:** Gated DSA on the 24 full-attention positions, selecting top-2048 entries.

_Notes:_ index_rope_dim=0, index_k_norm_type=layernorm, index_topk_freq=1. Config retains a 64-dim qk_rope_head_dim but explicitly enables NoPE.

### FFN (hybrid)

**Dense intermediate size:** `33792`

**MoE:**

| | |
|---|---|
| Routed experts | 896 |
| Active experts per token | 16 |
| Shared experts | 2 |
| Per-expert intermediate size | 3072 |
| Routed-expert latent dim | 3584 |

**Routing:** Sigmoid routing; topk_method=noaux_tc; probabilities renormalized. Exact load-balancing training loss is not disclosed for this refresh.

**Layer partition:** First FFN dense, remaining 92 use latent MoE.

### Components

| | |
|---|---|
| Activation | SiTU-GLU; activation_situ_beta=4, activation_situ_linear_beta=25. |
| Normalization | RMSNorm epsilon 1e-5; latent_moe_use_norm=true; DSA indexer keys use LayerNorm. |

**Embedding notes:** 163840 padded vocabulary in config (card rounds to 160K); untied embeddings.

### Residual connections

| | |
|---|---|
| Kind | `attnres` |
| Expansion factor (n_hc) | [Unknown/Not Disclosed] |
| Solver iterations | [Unknown/Not Disclosed] |
| Dynamic parameterization | `[Unknown/Not Disclosed]` |

_Notes:_ Checkpoint exposes attn_res_block_size=12. Detailed K3 pretraining residual implementation is not re-extracted here.

### Parallelism / infra

[Unknown/Not Disclosed]

## Training

| | |
|---|---|
| Optimizer | [Unknown/Not Disclosed] |
| Total training tokens | [Unknown/Not Disclosed] |

**LR schedule:** [Unknown/Not Disclosed]

**Data mix notes:** Vendor describes removing cyber-related content from mid-training and RL data for the open-weight release, while retaining general coding tasks. No domain proportions are disclosed.

### Alignment

**SFT:** [Unknown/Not Disclosed]

**RL method:** Large-scale joint reinforcement learning across hundreds of downstream domains; precise algorithm is undisclosed for K3.1 Pro.

**RLAIF:** `[Unknown/Not Disclosed]`

**Inference modes (runtime-switchable):**

| Name | Trigger | Description |
|---|---|---|
| `low` | reasoning_effort=low | Published low inference setting. |
| `high` | reasoning_effort=high | Published high inference setting. |
| `max` | reasoning_effort=max (default) | Published max inference setting. |

- **`low`**
    - Kwargs: `reasoning_effort=low`
    - Recommended sampling: `temperature=1.0`, `top_p=0.95`
- **`high`**
    - Kwargs: `reasoning_effort=high`
    - Recommended sampling: `temperature=1.0`, `top_p=0.95`
- **`max`**
    - Kwargs: `reasoning_effort=max`
    - Recommended sampling: `temperature=1.0`, `top_p=0.95`

**Reasoning effort:**

| | |
|---|---|
| API parameter | `reasoning_effort` |
| Delivery | `typed_option_message` |
| Scale | `discrete` |

| Level | Numeric value | Default | Rendering | Notes |
|---|---|---|---|---|
| `low` | — |  | `thinking_effort` guides on how much to think in your thinking channel (not including the response channel), supported values include `low`, `medium`, `high`, and `max`.<br>Now the system is invoked with `thinking_effort=low`. | — |
| `high` | — |  | `thinking_effort` guides on how much to think in your thinking channel (not including the response channel), supported values include `low`, `medium`, `high`, and `max`.<br>Now the system is invoked with `thinking_effort=high`. | — |
| `max` | — | ✓ | `thinking_effort` guides on how much to think in your thinking channel (not including the response channel), supported values include `low`, `medium`, `high`, and `max`.<br>Now the system is invoked with `thinking_effort=max`. | — |

**Unrecognized value:** Official encoder asserts membership in {low, high, max} when thinking is enabled.

_Notes:_ API parameter reasoning_effort maps to encoder kwarg thinking_effort. The injected explanation mentions medium, but the actual accepted set excludes it. API default max; encoder omits the option when no thinking_effort is passed. Preserve full assistant reasoning_content and tool_calls across turns.

### Advanced

**Self-distillation:** [Unknown/Not Disclosed]

**Mixed precision:** [Unknown/Not Disclosed]

### Quantization (shipped weights)

| | |
|---|---|
| Weight format | `mxfp4` |
| Activation format | `mxfp8` |
| Method | `qat` |
| Granularity | Group size 32, symmetric, 4-bit floating weights (compressed-tensors). |

**Scope:** Routed expert weights; config exclusion list preserves other modules.

_Notes:_ Card explicitly states MXFP4 weights / MXFP8 activations and QAT; do not label stored bfloat16 dtype as the complete weight format.

## Multimodal

| | |
|---|---|
| Modalities | text, image |
| Fusion | `native_early` |

**Fusion notes:** MoonViT-V2 401M vision encoder; API inputs must preserve multimodal message structure.

### Vision encoder

| | |
|---|---|
| Architecture | MoonViT-V2 |
| Depth (layers) | 27 |
| Hidden size | 1024 |
| Intermediate size | 4096 |
| Num heads | 12 |
| Patch size | 14 |
| Input channels | [Unknown/Not Disclosed] |
| Output dim → LM | 7168 |
| Spatial merge size | [Unknown/Not Disclosed] |
| Temporal patch size | [Unknown/Not Disclosed] |

## Open questions

- The explanation injected by encoding_k3.py still mentions medium, while its validation and the card accept only low/high/max.
- The full K3.1 pretraining/DSA-adaptation optimizer, token budget, learning-rate schedule, and RL algorithm are undisclosed; K3 history is not assumed to apply unchanged.
- No draft layer ships in text_config.num_nextn_predict_layers=0; the sources do not disclose a replacement speculative-decoding module.

---

_Generated from `data/extracted/kimi-k3.1-pro.json` by `python -m llm_tech_matrix.extraction.render`. Edit the JSON, not this file._
