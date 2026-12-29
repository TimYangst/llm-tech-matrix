# MiniMax-M3.1-Flash

> 中文版：[minimax-m3.1-flash.zh.md](./minimax-m3.1-flash.zh.md)

*Schema version: 10*

## Overview

| | |
|---|---|
| Family | MiniMax |
| Released | 2026-10 |
| Openness | Open weights |
| Total parameters | ~428B |
| Active parameters | 23B |

**Variant policy:** Public weights inspected at ce7f4df87d2e05262f5775f373dac4772f134041; repository-creation month is used when no release date is stated in the model card. Released multimodal weights now present at the pinned revision, superseding the earlier hosted-only source snapshot. MiniMax Community License; precision variants are not separate architectures.

## Sources

- <https://www.minimax.io/blog/minimax-m31f>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/raw/ce7f4df87d2e05262f5775f373dac4772f134041/README.md>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/raw/ce7f4df87d2e05262f5775f373dac4772f134041/config.json>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/raw/ce7f4df87d2e05262f5775f373dac4772f134041/chat_template.jinja>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/raw/ce7f4df87d2e05262f5775f373dac4772f134041/tokenizer_config.json>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/raw/ce7f4df87d2e05262f5775f373dac4772f134041/generation_config.json>
- <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/raw/ce7f4df87d2e05262f5775f373dac4772f134041/LICENSE>
- <https://huggingface.co/api/models/MiniMaxAI/MiniMax-M3.1-Flash>
- <https://docs.sglang.io/cookbook/autoregressive/MiniMax/MiniMax-M3.1.md>

## Architecture

### Backbone

| | |
|---|---|
| Layers | 60 |
| Hidden dim | 6144 |
| Context window | 1000000 |

**Context notes:** Card: up to 1,000,000 tokens; config capacity 1,048,576. Serving memory and configuration bound usable context.

### Attention (GQA)

| | |
|---|---|
| Variant | GQA |
| Heads | 64 |
| KV heads | 4 |
| Head dim | 128 |

**RoPE:** type=`standard`, base=`10000000`

**Attention notes:** Per-head QK norm; Gemma-style norm; swigluoai, alpha=1.702 and clamp=7.0; partial RoPE factor=0.5.

**Sparse attention:**

| | |
|---|---|
| Kind | `msa` |
| Selected entries (top-k) | 2048 |
| Indexer heads | 4 |
| Indexer head dim | 128 |
| KV compression ratio | None (block selection) |

**Selection rule:** Top-16 blocks of 128 tokens; max-pooled block scores plus 1 local block.

_Notes:_ All 60 attention layers sparse. The first three full-attention layers of M3 are replaced (card).

### FFN (hybrid)

**Dense intermediate size:** `12288`

**MoE:**

| | |
|---|---|
| Routed experts | 128 |
| Active experts per token | 4 |
| Shared experts | 1 |
| Per-expert intermediate size | 3072 |

**Routing:** Config: scoring_func=sigmoid, routed_scaling_factor=2.0, use_routing_bias=True

**Layer partition:** First 3 dense FFNs; remaining 57 MoE (moe_layer_freq).

### Components

| | |
|---|---|
| Activation | swigluoai |
| Normalization | RMSNorm (`rms_norm_eps=1e-06`) |

**Embedding notes:** vocab_size=200064; tie_word_embeddings=False.

### Auxiliary modules

**DSpark draft head**

| | |
|---|---|
| Purpose | `speculative_decoding` |
| Shipped in checkpoint | `True` |

_Notes:_ Card: replaces the earlier EAGLE-like MTP approach. Draft dimensions are not disclosed in this config.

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

**RL method:** [Unknown/Not Disclosed]

**RLAIF:** `[Unknown/Not Disclosed]`

**Reasoning effort:**

| | |
|---|---|
| API parameter | `reasoning_effort` |
| Delivery | `typed_option_message` |
| Scale | `[Unknown/Not Disclosed]` |

**Applies when:** When a non-null reasoning_effort is passed.

**Unrecognized value:** Template inserts the value without validating levels.

_Notes:_ Template emits <effort>VALUE</effort>; no supported level list or default is disclosed.

**Tool-call protocol:**

| | |
|---|---|
| Format | `xml-like` |
| Start token | `]<]minimax[>[<tool_call>` |
| End token | `]<]minimax[>[</tool_call>` |
| Arguments schema | Namespaced invoke/parameter XML blocks; exact namespace prefix is taken from the template. |

### Advanced

**Self-distillation:** [Unknown/Not Disclosed]

**Mixed precision:** [Unknown/Not Disclosed]

### Quantization (shipped weights)

| | |
|---|---|
| Weight format | `fp4+fp8 mixed` |
| Activation format | `dynamic MXFP8` |
| Method | `qat` |
| Granularity | attention 1 × 32 blocks; expert group_size=16 |

**Scope:** Routed MoE experts use NVFP4; attention paths use MXFP8; ignored layers kept separately.

_Notes:_ Config: quant_method=mxfp8, moe_quant_algo=NVFP4; card explicitly states quantization during training.

## Multimodal

| | |
|---|---|
| Modalities | text, image, video |
| Fusion | `native_early` |

**Fusion notes:** Vision encoder and language backbone are shipped together in the conditional-generation checkpoint; projector shape comes from the config.

### Vision encoder

| | |
|---|---|
| Architecture | clip_vision_model |
| Depth (layers) | 32 |
| Hidden size | 1280 |
| Intermediate size | 5120 |
| Num heads | 16 |
| Patch size | 14 |
| Input channels | 3 |
| Output dim → LM | 6144 |
| Spatial merge size | 2 |
| Temporal patch size | 2 |

_Notes:_ Config: image_size=672

### Vision token anchors (LM vocab IDs)

| | |
|---|---|
| image_token_id | 200025 |
| video_token_id | 200026 |
| vision_start_token_id | [Unknown/Not Disclosed] |
| vision_end_token_id | [Unknown/Not Disclosed] |

## Speculative decoding: official guidance

| | |
|---|---|
| Assessment | documented |
| Model-wide default enabled | [Unknown/Not Disclosed] |

Native draft design, framework algorithm name, physical module count, drafted-token count and recipe default are separate fields. No model-wide default-on behavior is inferred; hardware/workload-specific recipes can enable or disable speculation.

### dspark

| | |
|---|---|
| Draft weights | in_checkpoint |
| Draft model | [Unknown/Not Disclosed] |
| Recipe IDs | dspark-sglang |

Vendor card explicitly says DSpark replaces the earlier EAGLE-like MTP approach.

- [DSpark draft](https://docs.sglang.io/cookbook/autoregressive/MiniMax/MiniMax-M3.1.md): The checkpoint ships the DSpark draft in its own dspark/ subfolder.

### dflash

| | |
|---|---|
| Draft weights | separate_checkpoint |
| Draft model | RadixArk/Minimax-M3.1-Flash-Dflash2 |
| Recipe IDs | dflash2-sglang |

- [DFlash2 draft](https://docs.sglang.io/cookbook/autoregressive/MiniMax/MiniMax-M3.1.md): --speculative-algorithm DFLASH --speculative-draft-model-path RadixArk/Minimax-M3.1-Flash-Dflash2

**dspark-sglang:** Bundled DSpark auto-discovery

| | |
|---|---|
| Engine algorithm | DSPARK |
| Draft tokens | [Unknown/Not Disclosed] |
| Token-count parameter | [Unknown/Not Disclosed] |
| Recipe default enabled | [Unknown/Not Disclosed] |
| Engine | sglang |
| Conditions | — |

| | |
|---|---|
| --speculative-algorithm | DSPARK |

**dflash2-sglang:** Separate DFlash2 draft

| | |
|---|---|
| Engine algorithm | DFLASH |
| Draft tokens | [Unknown/Not Disclosed] |
| Token-count parameter | [Unknown/Not Disclosed] |
| Recipe default enabled | False |
| Engine | sglang |
| Conditions | Blackwell; no DP-Attention; colocated serving |

| | |
|---|---|
| --speculative-algorithm | DFLASH |
| --speculative-draft-model-path | RadixArk/Minimax-M3.1-Flash-Dflash2 |
| --speculative-use-block-verification | true |

## Inference execution

Assessment: documented

Only source-documented inference guidance is asserted.

### Bundled DSpark auto-discovery (`dspark-sglang`)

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
| --speculative-algorithm | DSPARK |

Without --speculative-draft-model-path the server discovers dspark/ in the model repo/local directory. H200 recipes start speculation off; enable DSpark from Balanced. Blackwell monokernel and PD paths have additional restrictions; no universal default is claimed.

**Evidence:**

- [DSpark draft](https://docs.sglang.io/cookbook/autoregressive/MiniMax/MiniMax-M3.1.md): The checkpoint ships the DSpark draft in its own dspark/ subfolder.

### Separate DFlash2 draft (`dflash2-sglang`)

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
| --speculative-draft-model-path | RadixArk/Minimax-M3.1-Flash-Dflash2 |
| --speculative-use-block-verification | true |

Conditions: Blackwell; no DP-Attention; colocated serving

Block verification accepts sampled draft proposals jointly. Not supported on H200 or the listed TP4 monokernel recipe.

**Evidence:**

- [DFlash2 draft](https://docs.sglang.io/cookbook/autoregressive/MiniMax/MiniMax-M3.1.md): --speculative-algorithm DFLASH --speculative-draft-model-path RadixArk/Minimax-M3.1-Flash-Dflash2

## Open questions

- The release-specific pretraining token count, learning-rate schedule and full post-training recipe are not disclosed in the registered sources.
- The advertised 1,000,000-token context differs from max_position_embeddings=1,048,576. Canonical context uses the advertised 1,000,000 tokens; the larger config capacity is recorded as a note.

---

_Generated from `data/extracted/minimax-m3.1-flash.json` by `python -m llm_tech_matrix.extraction.render`. Edit the JSON, not this file._
