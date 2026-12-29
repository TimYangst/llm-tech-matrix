# MiMo-V2.6-Flash-MOPD

> 中文版：[mimo-v2.6-flash-mopd.zh.md](./mimo-v2.6-flash-mopd.zh.md)

*Schema version: 10*

## Overview

| | |
|---|---|
| Family | MiMo |
| Released | 2026-09 |
| Openness | Open weights |
| Total parameters | 309B |
| Active parameters | 15B |

**Variant policy:** Public weights inspected at a4e75e0c97f418be3bca40d6371c3a09638c0b94; repository-creation month is used when no release date is stated in the model card. MIT card. MOPD upgrade of Flash-RL, with Pro/RL/Distill siblings separate. Text/image/video/audio understanding; no audio-generation capability claimed.

## Sources

- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/raw/a4e75e0c97f418be3bca40d6371c3a09638c0b94/README.md>
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/raw/a4e75e0c97f418be3bca40d6371c3a09638c0b94/config.json>
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/raw/a4e75e0c97f418be3bca40d6371c3a09638c0b94/chat_template.jinja>
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/raw/a4e75e0c97f418be3bca40d6371c3a09638c0b94/tokenizer_config.json>
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/raw/a4e75e0c97f418be3bca40d6371c3a09638c0b94/generation_config.json>
- <https://huggingface.co/api/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD>

## Architecture

### Backbone

| | |
|---|---|
| Layers | 48 |
| Hidden dim | 4096 |
| Context window | 1048576 |

### Attention (hybrid)

| | |
|---|---|
| Variant | hybrid |
| Heads | 64 |
| KV heads | 4 |
| Head dim | 192 |

**RoPE:** type=`standard`, base=`10000000`

**Hybrid attention variants:**

| Name | Family | Q heads | KV heads | Head dim | RoPE | Notes |
|---|---|---|---|---|---|---|
| `sliding_window_attention` | `sliding_window` | 64 | 8 | 192 | — | 39 SWA layers; V head dim128; window128; learned attention sink bias. |
| `gqa` | `gqa` | 64 | 4 | 192 | — | 9 global layers; V head dim128. |

**Layer pattern:** Global attention at config hybrid_layer_pattern=0; SWA at 1. Raw zero-indexed global layers: [0, 5, 11, 17, 23, 29, 35, 41, 47]

### FFN (hybrid)

**Dense intermediate size:** `16384`

**MoE:**

| | |
|---|---|
| Routed experts | 256 |
| Active experts per token | 8 |
| Shared experts | 0 |
| Per-expert intermediate size | 2048 |

**Routing:** Config: scoring_func=sigmoid, topk_method=noaux_tc, topk_group=1, n_group=1, norm_topk_prob=True, moe_router_dtype=bfloat16

**Layer partition:** Layer0 dense FFN; remaining47 MoE; no shared experts (card).

### Components

| | |
|---|---|
| Activation | silu |
| Normalization | [Unknown/Not Disclosed] |

**Embedding notes:** vocab_size=152576; tie_word_embeddings=False.

### Auxiliary modules

**DFlash-style speculative decoder**

| | |
|---|---|
| Purpose | `speculative_decoding` |
| Shipped in checkpoint | `True` |

**Architecture:** Card:5 SWA layers, window1024, predicting7 subsequent tokens per forward pass.

_Notes:_ Config num_nextn_predict_layers=3 differs from card 5-layer drafter; kept as a source disagreement rather than conflated with MTP horizon.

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

**RL method:** MOPD2 after the Flash-RL checkpoint; exact Flash-RL objective not restated in this card.

**RLAIF:** `[Unknown/Not Disclosed]`

**Post-training stages:**

| # | Name | Method | Description |
|---|---|---|---|
| 1 | MOPD2 capability integration | `Multi-teacher on-policy distillation` | Three update streams: standard MOPD full rollouts, teacher-prefix OPD one-turn continuations, and SFT-prefix OPD. mixRL teachers cover verifiable domains; SFT teachers cover open domains without reliable rewards. |
| 2 | Tool-call repetition mitigation | `Specialized-teacher OPD` | Short teacher run folded into the normal MOPD pass to reduce repeated or near-identical tool calls. |

### Advanced

**Self-distillation:** [Unknown/Not Disclosed]

**Mixed precision:** [Unknown/Not Disclosed]

### Quantization (shipped weights)

| | |
|---|---|
| Weight format | `fp4+fp8 mixed` |
| Activation format | `dynamic FP8 e4m3` |
| Method | `[Unknown/Not Disclosed]` |
| Granularity | FP8 128×128 weight blocks; MXFP4 block32 |

**Scope:** Config quant_method=fp8 with store_dtype=mxfp4; attention o_proj entries ignored.

_Notes:_ The release config records mixed storage precision; the card does not state whether this checkpoint’s quantization is QAT or PTQ.

## Multimodal

| | |
|---|---|
| Modalities | text, image, video, audio |
| Fusion | `native_early` |

**Fusion notes:** Vision encoder and language backbone are shipped together in the conditional-generation checkpoint; projector shape comes from the config.

### Vision encoder

| | |
|---|---|
| Architecture | MiMo ViT;681M parameters;28 layers(24 SWA+4 global). |
| Depth (layers) | 28 |
| Hidden size | 1280 |
| Intermediate size | 4608 |
| Num heads | 32 |
| Patch size | 16 |
| Input channels | 3 |
| Output dim → LM | 4096 |
| Spatial merge size | 2 |
| Temporal patch size | 2 |

_Notes:_ Config:

### Vision token anchors (LM vocab IDs)

| | |
|---|---|
| image_token_id | 151655 |
| video_token_id | 151656 |
| vision_start_token_id | 151652 |
| vision_end_token_id | 151653 |

**Audio encoder:** 308M AudioTokenizer:24 layers(12 SWA+12 global), hidden1024,20 RVQ codebooks;127M audio patch encoder:6 layers,4 frames per patch(25Hz→6.25Hz).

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
| Recipe IDs | mtp-sglang |

DFlash-style architecture description; not a claim that the native drafter is DSpark.

- [Speculative Decoder](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/raw/a4e75e0c97f418be3bca40d6371c3a09638c0b94/README.md): 5-layer SWA MTP drafter (DFlash-style). Predicts 7 subsequent tokens per forward pass for parallel verification.

**mtp-sglang:** SGLang EAGLE interface for the released drafter

| | |
|---|---|
| Engine algorithm | EAGLE |
| Draft tokens | 4 |
| Token-count parameter | --speculative-num-draft-tokens |
| Recipe default enabled | [Unknown/Not Disclosed] |
| Engine | sglang |
| Conditions | — |

| | |
|---|---|
| --speculative-algorithm | EAGLE |
| --speculative-num-steps | 3 |
| --speculative-eagle-topk | 1 |
| --speculative-num-draft-tokens | 4 |

## Inference execution

Assessment: documented

Only source-documented inference guidance is asserted.

### SGLang EAGLE interface for the released drafter (`mtp-sglang`)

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
| --speculative-algorithm | EAGLE |
| --speculative-num-steps | 3 |
| --speculative-eagle-topk | 1 |
| --speculative-num-draft-tokens | 4 |

Card describes a DFlash-style five-layer MTP drafter but the launch example uses EAGLE 3/1/4. Architecture horizon, physical layer count and engine draft settings must not be conflated.

**Evidence:**

- [Speculative Decoder](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/raw/a4e75e0c97f418be3bca40d6371c3a09638c0b94/README.md): 5-layer SWA MTP drafter (DFlash-style). Predicts 7 subsequent tokens per forward pass for parallel verification.
- [SGLang deployment](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/raw/a4e75e0c97f418be3bca40d6371c3a09638c0b94/README.md): --speculative-num-steps 3

## Open questions

- The release-specific pretraining token count, learning-rate schedule and full post-training recipe are not disclosed in the registered sources.
- The card describes a 5-layer drafter predicting7 tokens, while config num_nextn_predict_layers=3. Layer count and prediction horizon are distinct; implementation/weight index is needed to reconcile them.

---

_Generated from `data/extracted/mimo-v2.6-flash-mopd.json` by `python -m llm_tech_matrix.extraction.render`. Edit the JSON, not this file._
