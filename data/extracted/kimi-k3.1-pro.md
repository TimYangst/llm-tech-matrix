# Kimi-K3.1-Pro

> 中文版：[kimi-k3.1-pro.zh.md](./kimi-k3.1-pro.zh.md)

*Schema version: 10*

## Overview

| | |
|---|---|
| Family | Kimi |
| Released | 2026-11 |
| Openness | Open weights |
| Total parameters | 2.8T |
| Active parameters | 104B |

**Variant policy:** Public weights inspected at c51ef0766d2cef8b78c972f97710245f9866c939; repository-creation month is used when no release date is stated in the model card. Open release under custom Kimi-K3.1-Pro License. Hosted Highspeed is announced separately with 2–3× speed; no separate Highspeed checkpoint is claimed.

## Sources

- <https://huggingface.co/moonshotai/Kimi-K3.1-Pro/raw/c51ef0766d2cef8b78c972f97710245f9866c939/README.md>
- <https://huggingface.co/moonshotai/Kimi-K3.1-Pro/raw/c51ef0766d2cef8b78c972f97710245f9866c939/config.json>
- <https://huggingface.co/moonshotai/Kimi-K3.1-Pro/raw/c51ef0766d2cef8b78c972f97710245f9866c939/tokenizer_config.json>
- <https://huggingface.co/moonshotai/Kimi-K3.1-Pro/raw/c51ef0766d2cef8b78c972f97710245f9866c939/generation_config.json>
- <https://huggingface.co/moonshotai/Kimi-K3.1-Pro/raw/c51ef0766d2cef8b78c972f97710245f9866c939/LICENSE>
- <https://www.kimi.ai/blog/kimi-k3-1-pro>
- <https://huggingface.co/api/models/moonshotai/Kimi-K3.1-Pro>
- <https://docs.sglang.io/cookbook/autoregressive/Moonshotai/Kimi-K3.1-Pro.md>
- <https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro.md>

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
| `kda` | `linear_attention` | 96 | 96 | 128 | — | 69 layers; 1-based IDs in linear_attn_config; gate_lower_bound=-5.0. |
| `gated_mla` | `mla` | 96 | [Unknown/Not Disclosed] | [Unknown/Not Disclosed] | NoPE | 24 Gated DSA layers replace K3 Gated MLA; latent KV compression retained. |

**Layer pattern:** 69 KDA + 24 Gated DSA; 1-based Full/DSA IDs: [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 93]

**Sparse attention:**

| | |
|---|---|
| Kind | `dsa` |
| Selected entries (top-k) | 2048 |
| Indexer heads | 32 |
| Indexer head dim | 128 |

**Selection rule:** Top-2048 keys per query; dsa_config indexer has no RoPE.

_Notes:_ Gated DSA replaces the full-attention Gated MLA layers of Kimi K3; this is an attention change as well as a post-training update.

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

**Routing:** Config: topk_method=noaux_tc, topk_group=1, routed_scaling_factor=1.0, moe_router_activation_func=sigmoid

**Layer partition:** First 1 dense layers, remaining layers MoE.

### Components

| | |
|---|---|
| Activation | SiTU-GLU (card); activation_situ_beta=4, activation_situ_linear_beta=25. |
| Normalization | RMSNorm (`rms_norm_eps=1e-05`) |

**Embedding notes:** vocab_size=163840; tie_word_embeddings=False.

### Residual connections

| | |
|---|---|
| Kind | `attnres` |
| Expansion factor (n_hc) | 1 |
| Solver iterations | [Unknown/Not Disclosed] |
| Dynamic parameterization | `[Unknown/Not Disclosed]` |

**Constraint:** [Unknown/Not Disclosed]

_Notes:_ attn_res_block_size=12; do not infer the complete operator from this config.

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

**RL method:** Large-scale joint RL across hundreds of downstream domains; exact objective undisclosed.

**RLAIF:** `[Unknown/Not Disclosed]`

**Post-training stages:**

| # | Name | Method | Description |
|---|---|---|---|
| 1 | K3.1 Pro joint RL | `Joint reinforcement learning` | Post-trained from Kimi K3 with substantially more post-training compute. Open-release cyber-related data was removed from both mid-training and RL mixes (official blog). |

**Inference modes (runtime-switchable):**

| Name | Trigger | Description |
|---|---|---|
| `reasoning_effort=low` | Set top-level reasoning_effort=low | Card-supported effort level. |
| `reasoning_effort=high` | Set top-level reasoning_effort=high | Card-supported effort level. |
| `reasoning_effort=max` | Default. | Card-supported effort level. |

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
| `low` | — |  | Top-level reasoning_effort request field | — |
| `high` | — |  | Top-level reasoning_effort request field | — |
| `max` | — | ✓ | Top-level reasoning_effort request field | — |

**Applies when:** Model Usage in the pinned card; exact token rendering not disclosed.

### Advanced

**Self-distillation:** [Unknown/Not Disclosed]

**Mixed precision:** [Unknown/Not Disclosed]

### Quantization (shipped weights)

| | |
|---|---|
| Weight format | `mxfp4` |
| Activation format | `mxfp8` |
| Method | `qat` |
| Granularity | group_size=32, symmetric floating weights |

**Scope:** Routed expert weights; config excludes attention, shared experts, router, LM head, vision and projector.

## Multimodal

| | |
|---|---|
| Modalities | text, image |
| Fusion | `native_early` |

**Fusion notes:** Native image/text model (card); 401M vision encoder; patchmergerv2 projector (config).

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

_Notes:_ Config: merge_type=sd2_tpool, merge_kernel_size=[2, 2], mm_projector_type=patchmergerv2

### Vision token anchors (LM vocab IDs)

| | |
|---|---|
| image_token_id | [Unknown/Not Disclosed] |
| video_token_id | [Unknown/Not Disclosed] |
| vision_start_token_id | [Unknown/Not Disclosed] |
| vision_end_token_id | [Unknown/Not Disclosed] |

## Speculative decoding: official guidance

| | |
|---|---|
| Assessment | documented |
| Model-wide default enabled | [Unknown/Not Disclosed] |

Native draft design, framework algorithm name, physical module count, drafted-token count and recipe default are separate fields. No model-wide default-on behavior is inferred; hardware/workload-specific recipes can enable or disable speculation.

### dflash

| | |
|---|---|
| Draft weights | separate_checkpoint |
| Draft model | RadixArk/Kimi-K3.1-Dflash2-Preview |
| Recipe IDs | dflash2-sglang |

- [Spec Decode](https://docs.sglang.io/cookbook/autoregressive/Moonshotai/Kimi-K3.1-Pro.md): DFLASH with the Kimi-K3.1-Dflash2-Preview draft.

### dspark

| | |
|---|---|
| Draft weights | separate_checkpoint |
| Draft model | Inferact/Kimi-K3.1-Pro-DSpark |
| Recipe IDs | dspark-vllm-ascend |

- [Kimi K3.1 Pro on Ascend](https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro.md): Use the DSpark sliding-window draft on both platforms.

**dflash2-sglang:** SGLang external DFlash2

| | |
|---|---|
| Engine algorithm | DFLASH |
| Draft tokens | 8 |
| Token-count parameter | [Unknown/Not Disclosed] |
| Recipe default enabled | [Unknown/Not Disclosed] |
| Engine | sglang |
| Conditions | NVIDIA recipe; explicit request-cap setting required |

| | |
|---|---|
| --speculative-algorithm | DFLASH |
| --speculative-draft-model-path | RadixArk/Kimi-K3.1-Dflash2-Preview |
| --enable-linear-replayssm-spec | true |

**dspark-vllm-ascend:** vLLM-Ascend external DSpark

| | |
|---|---|
| Engine algorithm | dspark |
| Draft tokens | [Unknown/Not Disclosed] |
| Token-count parameter | [Unknown/Not Disclosed] |
| Recipe default enabled | [Unknown/Not Disclosed] |
| Engine | vllm-ascend |
| Conditions | Ascend A3 W4A8 or 950DT W4A8 MXFP; platform-specific v0.34.0 image |

| | |
|---|---|
| --speculative-config | {"method": "dspark", "model": "Inferact/Kimi-K3.1-Pro-DSpark"} |

## Inference execution

Assessment: documented

Only source-documented inference guidance is asserted.

### SGLang external DFlash2 (`dflash2-sglang`)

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

Engine: sglang; hardware: [Unknown/Not Disclosed]

| | |
|---|---|
| --speculative-algorithm | DFLASH |
| --speculative-draft-model-path | RadixArk/Kimi-K3.1-Dflash2-Preview |
| --enable-linear-replayssm-spec | true |

Conditions: NVIDIA recipe; explicit request-cap setting required

Block 8 in the stated recipe, block 6 for high-throughput DCP8 decode; other AMD/TPU recipes differ. Use the same draft-ring setting on both PD roles.

**Evidence:**

- [Spec Decode](https://docs.sglang.io/cookbook/autoregressive/Moonshotai/Kimi-K3.1-Pro.md): DFLASH with the Kimi-K3.1-Dflash2-Preview draft.

### vLLM-Ascend external DSpark (`dspark-vllm-ascend`)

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

Engine: vllm-ascend; hardware: [Unknown/Not Disclosed]

| | |
|---|---|
| --speculative-config | {"method": "dspark", "model": "Inferact/Kimi-K3.1-Pro-DSpark"} |

Conditions: Ascend A3 W4A8 or 950DT W4A8 MXFP; platform-specific v0.34.0 image

Resolve target and external draft through ModelScope or identical local mounts. The source also scopes off TPU speculative support; no default-on model claim is made.

**Evidence:**

- [Kimi K3.1 Pro on Ascend](https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro.md): Use the DSpark sliding-window draft on both platforms.

## Open questions

- The release-specific pretraining token count, learning-rate schedule and full post-training recipe are not disclosed in the registered sources.
- K3.1 uses 1-based attention layer IDs; canonical notes preserve that convention rather than treating them as zero-based.

---

_Generated from `data/extracted/kimi-k3.1-pro.json` by `python -m llm_tech_matrix.extraction.render`. Edit the JSON, not this file._
