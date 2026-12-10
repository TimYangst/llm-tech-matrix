# MiMo-V2.6-Flash-MOPD

> 中文版：[mimo-v2.6-flash-mopd.zh.md](./mimo-v2.6-flash-mopd.zh.md)

*Schema version: 8*

## Overview

| | |
|---|---|
| Family | MiMo |
| Released | 2026-09 |
| Openness | Open weights |
| Total parameters | 309B (card; hub tensor accounting may differ) |
| Active parameters | 15B |

**Variant policy:** MIT-licensed MOPD successor to MiMo-V2.6-Flash-RL. Pro/Flash and RL/MOPD are separate checkpoints, not runtime effort modes. The selected record is the Flash MOPD release; Pro dimensions and token budget must not be substituted. Dated official September 27 repetition-analysis blog announces the MOPD checkpoints; HF repository creation is not used as a launch-date proxy.

## Sources

- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/resolve/a4e75e0c97f418be3bca40d6371c3a09638c0b94/config.json>
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/resolve/a4e75e0c97f418be3bca40d6371c3a09638c0b94/README.md>
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/resolve/a4e75e0c97f418be3bca40d6371c3a09638c0b94/chat_template.jinja>
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/resolve/a4e75e0c97f418be3bca40d6371c3a09638c0b94/configuration_mimo_v2.py>
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/resolve/a4e75e0c97f418be3bca40d6371c3a09638c0b94/modeling_mimo_v2.py>
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/resolve/a4e75e0c97f418be3bca40d6371c3a09638c0b94/dflash/config.json>
- <https://huggingface.co/api/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD>
- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/resolve/9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92/MiMo_V2_6_technical_report.pdf>
- <https://mimo.xiaomi.com/blog/mimo-v2-6-tool-call-repetition>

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

RoPE scaling:

```json
{
  "partial_rotary_factor": 0.334,
  "rope_theta": 10000000.0,
  "rope_type": "default",
  "type": "default"
}
```

**Hybrid attention variants:**

| Name | Family | Q heads | KV heads | Head dim | RoPE | Notes |
|---|---|---|---|---|---|---|
| `sliding_window_attention` | `sliding_window` | 64 | 8 | 192 | SWA theta 10000. | 39 SWA layers, 128-token window; V head width 128; sink bias enabled. |
| `gqa` | `gqa` | 64 | 4 | 192 | Global theta 10000000; partial_rotary_factor=0.334. | 9 global layers; V head width 128. |

**Layer pattern:** 48 layers: hybrid_layer_pattern 0=global (9), 1=SWA (39); first layer global and dense FFN.

**Attention notes:** Head_dim records Q/K width 192; V width is separately 128. SWA is content-blind and is not recorded as DSA/QSA sparse attention.

### FFN (hybrid)

**Dense intermediate size:** `16384`

**MoE:**

| | |
|---|---|
| Routed experts | 256 |
| Active experts per token | 8 |
| Shared experts | 0 |
| Per-expert intermediate size | 2048 |

**Routing:** Sigmoid noaux_tc top-k routing with normalized selected scores; no shared expert.

**Layer partition:** First layer dense, remaining 47 sparse MoE.

### Components

| | |
|---|---|
| Activation | SiLU/SwiGLU. |
| Normalization | layernorm_epsilon=1e-6. |

**Embedding notes:** Vocabulary 152576; untied embeddings.

### Auxiliary modules

**DFlash-style MTP drafter**

| | |
|---|---|
| Purpose | `speculative_decoding` |
| Shipped in checkpoint | `True` |

**Architecture:** Separate dflash/ five-layer non-causal SWA draft, window 1024, block_size=8; predicts seven subsequent tokens for verification.

_Notes:_ The shipped five-layer DFlash drafter and its block_size=8 are distinct from the historical MTP-3 rollout configuration inherited from SFT. Report section 6 describes default block-6 for RL rollouts; deployment draft block size is a separate setting.

### Parallelism / infra

[Unknown/Not Disclosed]

## Training

| | |
|---|---|
| Optimizer | AdamW in pretraining; switch hidden matrices to Muown (Muon with row-norm control) in mid-training/RL, retaining AdamW for embeddings, LM head and router (report section 3.2). |
| Total training tokens | 48T Flash pretraining: 26T text-only + 22T omni-modal (not Pro's 30T). |

**LR schedule:** [Unknown/Not Disclosed]

**Data mix notes:** Text corpus includes web, books, academic papers, code and STEM; vision covers captions/OCR/grounding/GUI/video; audio includes speech-text interleaving, ASR and captioning. Mid-training extends 256K to 1M; domain percentages undisclosed.

### Training objectives (beyond next-token prediction)

**Multi-Token Prediction (MTP):**

| | |
|---|---|
| Depth (D) | [Unknown/Not Disclosed] |
| Loss weight schedule | [Unknown/Not Disclosed] |

_Shared modules:_ Report section 2.1 explicitly uses SWA+dense-FFN MTP during pretraining. Section 6 describes MTP-3 inherited from SFT, then replaced by DFlash in RL rollouts.

### Alignment

**SFT:** Large-scale agentic demonstrations; SFT-prefix histories also enter MOPD2.

**RL method:** Mixed-task GRPO followed by MOPD2 multi-teacher on-policy distillation.

**RLAIF:** `[Unknown/Not Disclosed]`

**Post-training stages:**

| # | Name | Method | Description |
|---|---|---|---|
| 1 | Mixed-task RL | `rl` | Code/general/visual agents and cyber tasks; GRPO with multi-harness training and frozen router. |
| 2 | MOPD2 | `distillation` | Combine autonomous student rollouts, teacher-prefix single-turn rollouts and SFT-prefix single-turn rollouts. Specialized teachers also mitigate repeated tool calls. |

### Advanced

**Self-distillation:** [Unknown/Not Disclosed]

**Mixed precision:** [Unknown/Not Disclosed]

### Quantization (shipped weights)

| | |
|---|---|
| Weight format | `mxfp4` |
| Activation format | `FP8 E4M3 dynamic (config fmt=e4m3; no MXFP8 inference is made)` |
| Method | `qat` |
| Granularity | mxfp4_block_size=32; weight_block_size=[128,128] also serialized for the FP8 path. |

**Pipeline stage:** MXFP4 QAT introduced in mid-training (report section 3.2).

_Notes:_ Store dtype mxfp4 differs from the top-level bfloat16 dtype. Exact module scope remains undisclosed here.

**Stability tricks:** Report section 5.4 freezes the MoE router during RL after diagnosing load collapse; MOPD checkpoint specifically targets tool-call repetition.

## Multimodal

| | |
|---|---|
| Modalities | text, image, video, audio |
| Fusion | `other` |

**Fusion notes:** Text-only backbone pretraining followed by joint omni-modal training with in-house vision/audio encoders; media inputs feed the language decoder.

### Vision encoder

| | |
|---|---|
| Architecture | MiMo ViT, 681M |
| Depth (layers) | 28 |
| Hidden size | 1280 |
| Intermediate size | 4608 |
| Num heads | 32 |
| Patch size | 16 |
| Input channels | [Unknown/Not Disclosed] |
| Output dim → LM | 4096 |
| Spatial merge size | 2 |
| Temporal patch size | 2 |

### Vision token anchors (LM vocab IDs)

| | |
|---|---|
| image_token_id | 151655 |
| video_token_id | 151656 |
| vision_start_token_id | 151652 |
| vision_end_token_id | 151653 |

**Audio encoder:** 308M AudioTokenizer plus 127M, six-layer audio patch encoder.

_Audio notes:_ Four 25-Hz code frames per patch become 6.25-Hz audio patches; input understanding does not assert audio waveform generation.

## Open questions

- The full pretraining LR schedule and quantized-module exclusion scope remain undisclosed in this extraction.
- The historical MTP-3 rollout setting, pretraining MTP objective and shipped five-layer DFlash module describe different stages; objective prediction depth/loss are not inferred from a draft configuration.
- Card reports 309B total; exact combined tensor accounting is not reconciled here.

---

_Generated from `data/extracted/mimo-v2.6-flash-mopd.json` by `python -m llm_tech_matrix.extraction.render`. Edit the JSON, not this file._
